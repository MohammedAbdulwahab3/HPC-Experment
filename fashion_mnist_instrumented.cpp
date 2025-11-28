
#include <bits/stdc++.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/wait.h>
#include <errno.h>
#include <string.h>
#include <chrono>
#include <thread>
#include <atomic>
#include <mutex>
#include <sys/resource.h>
#include <sys/statvfs.h>
#include <pthread.h>
#include <sched.h>

using namespace std;
using Clock = chrono::high_resolution_clock;

static inline double now_seconds() {
    return chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

// ---------------------- CSV loader ----------------------
bool load_fashion_csv(const string &path, vector<float> &X_flat, vector<int> &y, int &n, int &d) {
    ios::sync_with_stdio(false);
    ifstream fh(path);
    if (!fh.is_open()) {
        cerr << "Failed open CSV: " << path << "\n";
        return false;
    }
    string header;
    if (!getline(fh, header)) {
        cerr << "CSV empty\n";
        return false;
    }
    int cols = 0;
    for (char c : header) if (c == ',') ++cols;
    cols += 1;
    if (cols < 2) { cerr << "CSV has too few columns\n"; return false; }
    d = cols - 1;

    string line;
    n = 0;
    X_flat.clear();
    y.clear();
    X_flat.reserve(60000 * d);
    y.reserve(60000);

    while (getline(fh, line)) {
        if (line.empty()) continue;
        vector<float> row_vals;
        row_vals.reserve(cols);
        const char *p = line.c_str();
        char *end = nullptr;
        bool fallback = false;
        for (int i = 0; i < cols; ++i) {
            errno = 0;
            double v = strtod(p, &end);
            if (p == end) { fallback = true; break; }
            row_vals.push_back((float)v);
            p = end;
            if (*p == ',') ++p;
        }
        if (fallback) {
            row_vals.clear();
            stringstream ss(line);
            string tok;
            try {
                while (getline(ss, tok, ',')) {
                    size_t a = 0; while (a < tok.size() && isspace((unsigned char)tok[a])) ++a;
                    size_t b = tok.size(); while (b > a && isspace((unsigned char)tok[b-1])) --b;
                    string sub = tok.substr(a, b - a);
                    if (sub.empty()) { row_vals.push_back(0.0f); continue; }
                    row_vals.push_back((float)stod(sub));
                }
            } catch (...) {
                continue;
            }
        }
        if ((int)row_vals.size() != cols) continue;
        int lab = (int)row_vals[0];
        y.push_back(lab);
        for (int j = 1; j < cols; ++j) X_flat.push_back(row_vals[j] / 255.0f);
        ++n;
    }
    return true;
}

// ---------------------- math helpers ----------------------
inline void softmax(const vector<double> &z, vector<double> &out) {
    int C = (int)z.size();
    double m = z[0];
    for (int i=1;i<C;++i) if (z[i] > m) m = z[i];
    double s = 0.0;
    for (int i=0;i<C;++i) {
        out[i] = exp(z[i] - m);
        s += out[i];
    }
    if (s == 0.0) {
        for (int i=0;i<C;++i) out[i] = 1.0 / C;
    } else {
        for (int i=0;i<C;++i) out[i] /= s;
    }
}

double l2_norm_double(const vector<double> &v) {
    long double sum = 0.0L;
    for (double x : v) sum += (long double)x * (long double)x;
    return sqrt((double)sum);
}

double l2_norm_float(const vector<float> &v) {
    long double sum = 0.0L;
    for (float x : v) sum += (long double)x * (long double)x;
    return sqrt((double)sum);
}

// ---------------------- CPU / memory helpers ----------------------
void get_proc_rusage(double &user_s, double &sys_s) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    user_s = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6;
    sys_s = ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6;
}

long get_rss_kb() {
    FILE *f = fopen("/proc/self/statm", "r");
    if (!f) return -1;
    long size_pages=0, rss_pages=0;
    if (fscanf(f, "%ld %ld", &size_pages, &rss_pages) < 2) { fclose(f); return -1; }
    fclose(f);
    long page = sysconf(_SC_PAGESIZE);
    return (rss_pages * page) / 1024;
}

long get_shm_free_kb() {
    struct statvfs st;
    if (statvfs("/dev/shm", &st) != 0) return -1;
    unsigned long free_bytes = st.f_bavail * st.f_frsize;
    return (long)(free_bytes / 1024);
}

// ---------------------- prediction ----------------------
vector<int> predict(const vector<float> &W, const vector<float> &b, const vector<float> &X_flat, int n, int d, int C) {
    vector<int> preds(n);
    vector<double> logits(C);
    for (int i=0;i<n;++i) {
        int base = i * d;
        fill(logits.begin(), logits.end(), 0.0);
        for (int k=0;k<d;++k) {
            float xv = X_flat[base + k];
            if (xv == 0.0f) continue;
            int wrow = k * C;
            for (int j=0;j<C;++j) logits[j] += (double)xv * (double)W[wrow + j];
        }
        for (int j=0;j<C;++j) logits[j] += (double)b[j];
        int imax = 0; double m = logits[0];
        for (int j=1;j<C;++j) if (logits[j] > m) { m = logits[j]; imax = j; }
        preds[i] = imax;
    }
    return preds;
}

// ---------------------- threaded trainer (shard-based) with per-worker/core telemetry ----------------------

// allocate aligned double array
static double* alloc_aligned_doubles(size_t n) {
    void *ptr = nullptr;
    size_t bytes = n * sizeof(double);
    if (posix_memalign(&ptr, 64, bytes) != 0) return nullptr;
    double *arr = (double*)ptr;
    for (size_t i=0;i<n;++i) arr[i] = 0.0;
    return arr;
}

// worker compute grad but also record core hits into core_counts (array length num_cores)
void worker_compute_grad_and_corehist(const float *X_raw, const int *y_raw, int d, int C, const float *W, const float *b,
                         int s, int e, double *out_gradW, double *out_gradb, int &out_count,
                         int *out_core_counts, int num_cores) {
    vector<double> logits(C), probs(C);
    size_t WC = (size_t)d * (size_t)C;
    for (size_t i=0;i<WC;++i) out_gradW[i] = 0.0;
    for (int j=0;j<C;++j) out_gradb[j] = 0.0;
    // zero core counts
    for (int ci=0; ci<num_cores; ++ci) out_core_counts[ci] = 0;
    int cnt = 0;
    for (int i=s;i<e;++i) {
        // record which CPU this sample's work runs on (may be same for many iterations)
        int cur_cpu = sched_getcpu();
        if (cur_cpu >=0 && cur_cpu < num_cores) out_core_counts[cur_cpu]++;

        int yi = y_raw[i];
        int base = i * d;
        for (int j=0;j<C;++j) logits[j] = 0.0;
        for (int k=0;k<d;++k) {
            float xv = X_raw[base + k];
            if (xv == 0.0f) continue;
            int wrow = k * C;
            for (int j=0;j<C;++j) logits[j] += (double)xv * (double)W[wrow + j];
        }
        for (int j=0;j<C;++j) logits[j] += (double)b[j];
        softmax(logits, probs);
        for (int j=0;j<C;++j) {
            double err = probs[j] - (j==yi ? 1.0 : 0.0);
            out_gradb[j] += err;
            for (int k=0;k<d;++k) {
                float xv = X_raw[base + k];
                if (xv == 0.0f) continue;
                out_gradW[(size_t)k*C + j] += (double)xv * err;
            }
        }
        ++cnt;
    }
    out_count = cnt;
}

void train_threaded_shards_v2(const vector<float> &X_flat, const vector<int> &y, int n, int d, int C,
                           int epochs, int batch_size_unused, double lr, int n_threads,
                           bool pin_threads, int start_core, bool use_fifo,
                           vector<float> &W_out, vector<float> &b_out, double &time_s,
                           const string &metrics_csv, const string &baseline_csv) {
    vector<float> W(d * C, 0.0f), b(C, 0.0f);
    const float *X_raw = X_flat.data();
    const int *y_raw = y.data();

    int num_cores = (int)thread::hardware_concurrency();
    int workers = max(1, min(n_threads, n));
    size_t WC = (size_t)d * (size_t)C;

    // per-worker buffers
    vector<double*> gradW_workers(workers, nullptr);
    vector<double*> gradb_workers(workers, nullptr);
    vector<int> counts(workers, 0);
    // core hist arrays per worker
    vector<int*> core_hist(workers, nullptr);

    for (int t=0;t<workers;++t) {
        gradW_workers[t] = alloc_aligned_doubles(WC);
        gradb_workers[t] = alloc_aligned_doubles(C);
        core_hist[t] = (int*)aligned_alloc(64, sizeof(int)*num_cores);
        if (!gradW_workers[t] || !gradb_workers[t] || !core_hist[t]) { cerr << "alloc failed\n"; exit(1); }
    }

    ofstream mf(metrics_csv);
    // CSV header with no stray spaces; extra fields worker_times_s, worker_samples, core_dist_hist (semicolon-separated)
    mf << "epoch,epoch_time_s,samples,samples_per_s,cpu_user_s,cpu_sys_s,cpu_util_pct,rss_kb,shm_free_kb,";
    mf << "gradW_l2,gradb_l2,W_l2,b_l2,worker_times_s,worker_samples,core_dist_hist\n";
    mf.flush();

    // optional baseline reading: read average epoch_time_s from baseline csv (first col epoch_time_s)
    double baseline_epoch_time_avg = 0.0;
    int baseline_epochs = 0;
    if (!baseline_csv.empty()) {
        ifstream bf(baseline_csv);
        if (bf.is_open()) {
            string hdr; getline(bf, hdr);
            string ln;
            while (getline(bf, ln)) {
                if (ln.empty()) continue;
                stringstream ss(ln);
                string tok;
                // first token is epoch
                if (!getline(ss, tok, ',')) continue;
                // second token expected epoch_time_s
                if (!getline(ss, tok, ',')) continue;
                double t = atof(tok.c_str());
                baseline_epoch_time_avg += t;
                baseline_epochs++;
            }
            if (baseline_epochs>0) baseline_epoch_time_avg /= baseline_epochs;
            bf.close();
        } else {
            cerr << "Warning: unable to open baseline CSV: " << baseline_csv << "\n";
        }
    }

    auto t0 = Clock::now();

    for (int ep=0; ep<epochs; ++ep) {
        double epoch_wall_t0 = now_seconds();
        double cpu_user_t0, cpu_sys_t0; get_proc_rusage(cpu_user_t0, cpu_sys_t0);

        // compute shards
        vector<pair<int,int>> shards(workers);
        for (int t=0;t<workers;++t) {
            int s = (int)((long long)n * t / workers);
            int e = (int)((long long)n * (t+1) / workers);
            shards[t] = {s,e};
            // clear per-worker buffers and core_hist
            for (size_t i=0;i<WC;++i) gradW_workers[t][i] = 0.0;
            for (int j=0;j<C;++j) gradb_workers[t][j] = 0.0;
            for (int ci=0; ci<num_cores; ++ci) core_hist[t][ci] = 0;
            counts[t] = 0;
        }

        // spawn threads and record per-worker wall time
        vector<double> worker_time_s(workers, 0.0);
        vector<thread> pool;
        for (int t=0;t<workers;++t) {
            pool.emplace_back([&, t]() {
                if (pin_threads) {
                    cpu_set_t cpus;
                    CPU_ZERO(&cpus);
                    int core = (start_core + t) % max(1, num_cores);
                    CPU_SET(core, &cpus);
                    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpus);
                }
                if (use_fifo) {
                    struct sched_param schp; schp.sched_priority = 80;
                    pthread_setschedparam(pthread_self(), SCHED_FIFO, &schp);
                }
                double wt0 = now_seconds();
                worker_compute_grad_and_corehist(X_raw, y_raw, d, C, W.data(), b.data(),
                                    shards[t].first, shards[t].second,
                                    gradW_workers[t], gradb_workers[t], counts[t],
                                    core_hist[t], num_cores);
                double wt1 = now_seconds();
                worker_time_s[t] = wt1 - wt0;
            });
        }
        for (auto &th : pool) th.join();

        // reduce
        vector<double> total_gradW(WC, 0.0);
        vector<double> total_gradb(C, 0.0);
        int total_samples = 0;
        // combine core histograms
        vector<int> combined_core_hist(num_cores, 0);
        for (int t=0;t<workers;++t) {
            for (size_t idx=0; idx<WC; ++idx) total_gradW[idx] += gradW_workers[t][idx];
            for (int j=0;j<C; ++j) total_gradb[j] += gradb_workers[t][j];
            total_samples += counts[t];
            for (int ci=0; ci<num_cores; ++ci) combined_core_hist[ci] += core_hist[t][ci];
        }
        if (total_samples == 0) total_samples = n;

        double gradW_l2 = l2_norm_double(total_gradW);
        double gradb_l2 = l2_norm_double(total_gradb);
        double W_l2 = l2_norm_float(W);
        double b_l2 = l2_norm_float(b);

        // update parameters
        for (size_t idx=0; idx<WC; ++idx) W[idx] -= (float)(lr * (total_gradW[idx] / total_samples));
        for (int j=0;j<C;++j) b[j] -= (float)(lr * (total_gradb[j] / total_samples));

        double epoch_wall_t1 = now_seconds();
        double cpu_user_t1, cpu_sys_t1; get_proc_rusage(cpu_user_t1, cpu_sys_t1);
        double wall = epoch_wall_t1 - epoch_wall_t0;
        double cpu_user = cpu_user_t1 - cpu_user_t0;
        double cpu_sys = cpu_sys_t1 - cpu_sys_t0;
        double cpu_used = cpu_user + cpu_sys;
        double cpu_util_pct = 100.0 * (cpu_used / (wall * max(1, workers)) );
        long rss_kb = get_rss_kb();
        long shm_free_kb = get_shm_free_kb();
        double samples_per_s = (double)total_samples / max(1e-12, wall);

        // serialize worker arrays for CSV fields
        auto join_double_vec = [&](const vector<double> &v)->string{
            string s;
            for (size_t i=0;i<v.size();++i){
                if (i) s.push_back(';');
                char buf[64];
                snprintf(buf, sizeof(buf), "%.6f", v[i]);
                s += buf;
            }
            return s;
        };
        auto join_int_vec = [&](const vector<int> &v)->string{
            string s;
            for (size_t i=0;i<v.size();++i){
                if (i) s.push_back(';');
                s += to_string(v[i]);
            }
            return s;
        };
        // worker_samples vector
        vector<int> worker_samples_vec(workers);
        for (int t=0;t<workers;++t) worker_samples_vec[t] = counts[t];
        // combined core histogram string
        vector<int> combined_core_hist_vec(num_cores);
        for (int ci=0; ci<num_cores; ++ci) combined_core_hist_vec[ci] = combined_core_hist[ci];

        // log
        printf("Epoch %d/%d - threaded workers=%d wall=%.3f s samples=%d samples/s=%.1f cpu_user=%.3f sys=%.3f cpu_util=%.1f%% rss=%ld KB shm_free=%ld KB\n",
               ep+1, epochs, workers, wall, total_samples, samples_per_s, cpu_user, cpu_sys, cpu_util_pct, rss_kb, shm_free_kb);

        mf << (ep+1) << "," << wall << "," << total_samples << "," << samples_per_s << "," << cpu_user << "," << cpu_sys << "," << cpu_util_pct << "," << rss_kb << "," << shm_free_kb << ",";
        mf << gradW_l2 << "," << gradb_l2 << "," << W_l2 << "," << b_l2 << ",";
        mf << join_double_vec(worker_time_s) << "," << join_int_vec(worker_samples_vec) << "," << join_int_vec(combined_core_hist_vec) << "\n";
        mf.flush();
    } // end epochs

    auto t1 = Clock::now();
    time_s = chrono::duration<double>(t1 - t0).count();

    // if baseline provided, compute aggregated speedup/efficiency and print
    if (baseline_epoch_time_avg > 0.0) {
        // compute average epoch time from our metrics file: approximate by dividing total_time/epochs
        double my_avg_epoch_time = time_s / (double)max(1, (int)0 + 1); // not precise across epochs, but we can recompute by reading CSV
        // better: read metrics_csv and compute avg epoch_time_s
        ifstream mf_in(metrics_csv);
        string hdr; getline(mf_in,hdr);
        double sum_t=0.0; int cnt=0;
        string ln;
        while (getline(mf_in, ln)) {
            if (ln.empty()) continue;
            stringstream ss(ln);
            string tok;
            if (!getline(ss,tok,',')) continue; // epoch
            if (!getline(ss,tok,',')) continue; // epoch_time_s
            double et = atof(tok.c_str());
            sum_t += et; cnt++;
        }
        if (cnt>0) my_avg_epoch_time = sum_t / cnt;
        double speedup = baseline_epoch_time_avg / my_avg_epoch_time;
        double efficiency = speedup / (double)workers;
        printf("Baseline avg epoch_time_s=%.6f — this run avg epoch_time_s=%.6f => speedup=%.4fx, efficiency=%.2f%%\n",
               baseline_epoch_time_avg, my_avg_epoch_time, speedup, efficiency*100.0);
    }

    // free
    for (int t=0;t<workers;++t) {
        free(gradW_workers[t]);
        free(gradb_workers[t]);
        free(core_hist[t]);
    }
    W_out.swap(W);
    b_out.swap(b);
}

// ---------------------- sequential instrumented  ----------------------
void train_sequential_instrumented(const vector<float> &X_flat, const vector<int> &y, int n, int d, int C,
                      int epochs, int batch_size, double lr,
                      vector<float> &W_out, vector<float> &b_out, double &time_s, const string &metrics_csv, const string &baseline_csv) {
    vector<float> W(d * C, 0.0f);
    vector<float> b(C, 0.0f);
    vector<double> logits(C), probs(C);

    ofstream mf(metrics_csv);
    mf << "epoch,epoch_time_s,samples,samples_per_s,cpu_user_s,cpu_sys_s,cpu_util_pct,rss_kb,shm_free_kb,gradW_l2,gradb_l2,W_l2,b_l2\n";
    mf.flush();

    auto t0 = Clock::now();
    for (int ep=0; ep<epochs; ++ep) {
        double epoch_wall_t0 = now_seconds();
        double cpu_user_t0, cpu_sys_t0; get_proc_rusage(cpu_user_t0, cpu_sys_t0);

        vector<double> total_grad_W(d * C, 0.0);
        vector<double> total_grad_b(C, 0.0);
        int total_samples = 0;
        for (int s=0; s < n; s += batch_size) {
            int e = min(n, s + batch_size);
            for (int i=s; i<e; ++i) {
                int yi = y[i];
                int base = i * d;
                for (int j=0;j<C;++j) logits[j]=0.0;
                for (int k=0;k<d;++k) {
                    float xv = X_flat[base + k];
                    if (xv == 0.0f) continue;
                    int wrow = k * C;
                    for (int j=0;j<C;++j) logits[j] += (double)xv * (double)W[wrow + j];
                }
                for (int j=0;j<C;++j) logits[j] += (double)b[j];
                softmax(logits, probs);
                for (int j=0;j<C;++j) {
                    double err = probs[j] - (j==yi ? 1.0 : 0.0);
                    total_grad_b[j] += err;
                    for (int k=0;k<d;++k) {
                        float xv = X_flat[base + k];
                        if (xv == 0.0f) continue;
                        total_grad_W[k*C + j] += (double)xv * err;
                    }
                }
                ++total_samples;
            }
        }
        if (total_samples == 0) total_samples = n;

        double gradW_l2 = l2_norm_double(total_grad_W);
        double gradb_l2 = l2_norm_double(total_grad_b);
        double W_l2 = l2_norm_float(W);
        double b_l2 = l2_norm_float(b);

        for (int idx=0; idx<d*C; ++idx) W[idx] -= (float)(lr * (total_grad_W[idx] / total_samples));
        for (int j=0;j<C;++j) b[j] -= (float)(lr * (total_grad_b[j] / total_samples));

        double epoch_wall_t1 = now_seconds();
        double cpu_user_t1, cpu_sys_t1; get_proc_rusage(cpu_user_t1, cpu_sys_t1);
        double wall = epoch_wall_t1 - epoch_wall_t0;
        double cpu_user = cpu_user_t1 - cpu_user_t0;
        double cpu_sys = cpu_sys_t1 - cpu_sys_t0;
        double cpu_used = cpu_user + cpu_sys;
        double cpu_util_pct = 100.0 * (cpu_used / (wall * 1));
        long rss_kb = get_rss_kb();
        long shm_free_kb = get_shm_free_kb();
        double samples_per_s = (double)total_samples / max(1e-12, wall);

        printf("Epoch %d/%d - sequential wall=%.3f s samples=%d samples/s=%.1f cpu_user=%.3f sys=%.3f cpu_util=%.1f%% rss=%ld KB shm_free=%ld KB\n",
               ep+1, epochs, wall, total_samples, samples_per_s, cpu_user, cpu_sys, cpu_util_pct, rss_kb, shm_free_kb);

        mf << (ep+1) << "," << wall << "," << total_samples << "," << samples_per_s << "," << cpu_user << "," << cpu_sys << "," << cpu_util_pct << "," << rss_kb << "," << shm_free_kb << "," << gradW_l2 << "," << gradb_l2 << "," << W_l2 << "," << b_l2 << "\n";
        mf.flush();
    }
    auto t1 = Clock::now();
    time_s = chrono::duration<double>(t1 - t0).count();
    W_out.swap(W);
    b_out.swap(b);

    // baseline support - if baseline csv provided, compute speedup relative to it (done in threaded routine too)
    if (!baseline_csv.empty()) {
        // compute avg epoch_time in baseline file
        ifstream bf(baseline_csv);
        if (bf.is_open()) {
            string hdr; getline(bf,hdr);
            string ln; double sum=0.0; int cnt=0;
            while (getline(bf,ln)) {
                if (ln.empty()) continue;
                stringstream ss(ln);
                string tok;
                if (!getline(ss,tok,',')) continue;
                if (!getline(ss,tok,',')) continue;
                double et = atof(tok.c_str());
                sum += et; cnt++;
            }
            if (cnt>0) {
                double baseline_avg = sum/cnt;
                // compute our avg
                ifstream mf_in(metrics_csv);
                string h2; getline(mf_in,h2);
                double sum2=0.0; int cnt2=0;
                while (getline(mf_in,ln)) {
                    if (ln.empty()) continue;
                    stringstream ss(ln);
                    string tok;
                    if (!getline(ss,tok,',')) continue;
                    if (!getline(ss,tok,',')) continue;
                    double et = atof(tok.c_str());
                    sum2 += et; cnt2++;
                }
                if (cnt2>0) {
                    double myavg = sum2/cnt2;
                    double speedup = baseline_avg / myavg;
                    double efficiency = speedup / 1.0;
                    printf("[sequential baseline requested] baseline=%.6f myavg=%.6f speedup=%.4fx eff=%.2f%%\n", baseline_avg, myavg, speedup, efficiency*100.0);
                }
            }
        }
    }
}

// ---------------------- main ----------------------
int main(int argc, char** argv) {
    if (argc < 11) {
        cerr << "Usage: " << argv[0] << " train.csv test.csv epochs batch_size lr backend nworkers pin start_core metrics.csv [baseline_metrics.csv]\n";
        cerr << "backend: sequential | threaded\n";
        return 1;
    }
    string train_csv = argv[1];
    string test_csv = argv[2];
    int epochs = stoi(argv[3]);
    int batch_size = stoi(argv[4]);
    double lr = stod(argv[5]);
    string backend = argv[6];
    int nworkers = stoi(argv[7]);
    int pin = stoi(argv[8]);
    int start_core = stoi(argv[9]);
    string metrics_csv = argv[10];
    string baseline_csv = (argc >= 12) ? argv[11] : string("");

    vector<float> X_train_flat; X_train_flat.reserve(60000*784);
    vector<int> y_train; y_train.reserve(60000);
    vector<float> X_test_flat; X_test_flat.reserve(10000*784);
    vector<int> y_test; y_test.reserve(10000);

    int n_train=0, d_train=0;
    if (!load_fashion_csv(train_csv, X_train_flat, y_train, n_train, d_train)) {
        cerr << "Failed to load train CSV\n"; return 1;
    }
    int n_test=0, d_test=0;
    if (!load_fashion_csv(test_csv, X_test_flat, y_test, n_test, d_test)) {
        cerr << "Failed to load test CSV\n"; return 1;
    }
    if (d_train != d_test) {
        cerr << "Train/test feature dimension mismatch: " << d_train << " vs " << d_test << "\n";
        return 1;
    }
    int d = d_train;

    int C = 0;
    for (int lab : y_train) if (lab+1 > C) C = lab+1;
    if (C <= 0) { cerr << "No classes found in train labels\n"; return 1; }

    printf("Loaded train=%d samples, test=%d samples, d=%d, classes=%d\n", n_train, n_test, d, C);

    vector<float> W; vector<float> b;
    double time_s = 0.0;

    bool pin_threads = pin != 0;
    bool use_fifo = false;

    if (backend == "sequential") {
        train_sequential_instrumented(X_train_flat, y_train, n_train, d, C, epochs, batch_size, lr, W, b, time_s, metrics_csv, baseline_csv);
    } else if (backend == "threaded") {
        train_threaded_shards_v2(X_train_flat, y_train, n_train, d, C, epochs, batch_size, lr, nworkers, pin_threads, start_core, use_fifo, W, b, time_s, metrics_csv, baseline_csv);
    }
    else {
        cerr << "Unknown backend: " << backend << "\n";
        return 1;
    }

    printf("Training done. total_time=%.3f s\n", time_s);

    // Evaluate on test
    vector<int> preds = predict(W, b, X_test_flat, n_test, d, C);
    int correct = 0;
    for (int i=0;i<n_test;++i) if (preds[i] == y_test[i]) ++correct;
    double acc = 100.0 * (double)correct / n_test;
    printf("Test accuracy: %.3f%% (%d/%d)\n", acc, correct, n_test);

    return 0;
}

// fashion_mnist_instrumented_v2_optimized.cpp
// Compile:
// g++ -O3 -std=c++17 -pthread fashion_mnist_instrumented_v2_optimized.cpp -o fashion_mnist_instrumented_v2_optimized -lm

// Usage:
// ./fashion_mnist_instrumented_v2_optimized train.csv test.csv epochs batch_size lr backend nworkers pin start_core metrics.csv [baseline_metrics.csv]

// backend: sequential | threaded

// Notes:
// - Optimized inner loops for gradient accumulation: compute errs = probs - onehot, then for each NONZERO feature
//   do contiguous updates across classes: out_gradW[wrow + j] += xv * errs[j].
// - Keeps original CSV outputs and telemetry unchanged.





// #include <bits/stdc++.h>
// #include <sys/mman.h>
// #include <sys/stat.h>
// #include <fcntl.h>
// #include <unistd.h>
// #include <sys/wait.h>
// #include <errno.h>
// #include <string.h>
// #include <chrono>
// #include <thread>
// #include <atomic>
// #include <mutex>
// #include <sys/resource.h>
// #include <sys/statvfs.h>
// #include <pthread.h>
// #include <sched.h>

// using namespace std;
// using Clock = chrono::high_resolution_clock;

// static inline double now_seconds() {
//     return chrono::duration<double>(Clock::now().time_since_epoch()).count();
// }

// // ---------------------- CSV loader (unchanged) ----------------------
// bool load_fashion_csv(const string &path, vector<float> &X_flat, vector<int> &y, int &n, int &d) {
//     ios::sync_with_stdio(false);
//     ifstream fh(path);
//     if (!fh.is_open()) {
//         cerr << "Failed open CSV: " << path << "\n";
//         return false;
//     }
//     string header;
//     if (!getline(fh, header)) {
//         cerr << "CSV empty\n";
//         return false;
//     }
//     int cols = 0;
//     for (char c : header) if (c == ',') ++cols;
//     cols += 1;
//     if (cols < 2) { cerr << "CSV has too few columns\n"; return false; }
//     d = cols - 1;

//     string line;
//     n = 0;
//     X_flat.clear();
//     y.clear();
//     X_flat.reserve(60000 * d);
//     y.reserve(60000);

//     while (getline(fh, line)) {
//         if (line.empty()) continue;
//         vector<float> row_vals;
//         row_vals.reserve(cols);
//         const char *p = line.c_str();
//         char *end = nullptr;
//         bool fallback = false;
//         for (int i = 0; i < cols; ++i) {
//             errno = 0;
//             double v = strtod(p, &end);
//             if (p == end) { fallback = true; break; }
//             row_vals.push_back((float)v);
//             p = end;
//             if (*p == ',') ++p;
//         }
//         if (fallback) {
//             row_vals.clear();
//             stringstream ss(line);
//             string tok;
//             try {
//                 while (getline(ss, tok, ',')) {
//                     size_t a = 0; while (a < tok.size() && isspace((unsigned char)tok[a])) ++a;
//                     size_t b = tok.size(); while (b > a && isspace((unsigned char)tok[b-1])) --b;
//                     string sub = tok.substr(a, b - a);
//                     if (sub.empty()) { row_vals.push_back(0.0f); continue; }
//                     row_vals.push_back((float)stod(sub));
//                 }
//             } catch (...) {
//                 continue;
//             }
//         }
//         if ((int)row_vals.size() != cols) continue;
//         int lab = (int)row_vals[0];
//         y.push_back(lab);
//         for (int j = 1; j < cols; ++j) X_flat.push_back(row_vals[j] / 255.0f);
//         ++n;
//     }
//     return true;
// }

// // ---------------------- math helpers ----------------------
// inline void softmax(const vector<double> &z, vector<double> &out) {
//     int C = (int)z.size();
//     double m = z[0];
//     for (int i=1;i<C;++i) if (z[i] > m) m = z[i];
//     double s = 0.0;
//     for (int i=0;i<C;++i) {
//         out[i] = exp(z[i] - m);
//         s += out[i];
//     }
//     if (s == 0.0) {
//         for (int i=0;i<C;++i) out[i] = 1.0 / C;
//     } else {
//         for (int i=0;i<C;++i) out[i] /= s;
//     }
// }

// double l2_norm_double(const vector<double> &v) {
//     long double sum = 0.0L;
//     for (double x : v) sum += (long double)x * (long double)x;
//     return sqrt((double)sum);
// }

// double l2_norm_float(const vector<float> &v) {
//     long double sum = 0.0L;
//     for (float x : v) sum += (long double)x * (long double)x;
//     return sqrt((double)sum);
// }

// // ---------------------- CPU / memory helpers ----------------------
// void get_proc_rusage(double &user_s, double &sys_s) {
//     struct rusage ru;
//     getrusage(RUSAGE_SELF, &ru);
//     user_s = ru.ru_utime.tv_sec + ru.ru_utime.tv_usec * 1e-6;
//     sys_s = ru.ru_stime.tv_sec + ru.ru_stime.tv_usec * 1e-6;
// }

// long get_rss_kb() {
//     FILE *f = fopen("/proc/self/statm", "r");
//     if (!f) return -1;
//     long size_pages=0, rss_pages=0;
//     if (fscanf(f, "%ld %ld", &size_pages, &rss_pages) < 2) { fclose(f); return -1; }
//     fclose(f);
//     long page = sysconf(_SC_PAGESIZE);
//     return (rss_pages * page) / 1024;
// }

// long get_shm_free_kb() {
//     struct statvfs st;
//     if (statvfs("/dev/shm", &st) != 0) return -1;
//     unsigned long free_bytes = st.f_bavail * st.f_frsize;
//     return (long)(free_bytes / 1024);
// }

// // ---------------------- prediction ----------------------
// vector<int> predict(const vector<float> &W, const vector<float> &b, const vector<float> &X_flat, int n, int d, int C) {
//     vector<int> preds(n);
//     vector<double> logits(C);
//     for (int i=0;i<n;++i) {
//         int base = i * d;
//         fill(logits.begin(), logits.end(), 0.0);
//         for (int k=0;k<d;++k) {
//             float xv = X_flat[base + k];
//             if (xv == 0.0f) continue;
//             int wrow = k * C;
//             for (int j=0;j<C;++j) logits[j] += (double)xv * (double)W[wrow + j];
//         }
//         for (int j=0;j<C;++j) logits[j] += (double)b[j];
//         int imax = 0; double m = logits[0];
//         for (int j=1;j<C;++j) if (logits[j] > m) { m = logits[j]; imax = j; }
//         preds[i] = imax;
//     }
//     return preds;
// }

// // ---------------------- threaded trainer (shard-based) with per-worker/core telemetry ----------------------

// // allocate aligned double array
// static double* alloc_aligned_doubles(size_t n) {
//     void *ptr = nullptr;
//     size_t bytes = n * sizeof(double);
//     if (posix_memalign(&ptr, 64, bytes) != 0) return nullptr;
//     double *arr = (double*)ptr;
//     for (size_t i=0;i<n;++i) arr[i] = 0.0;
//     return arr;
// }

// // worker compute grad but also record core hits into core_counts (array length num_cores)
// void worker_compute_grad_and_corehist(const float *X_raw, const int *y_raw, int d, int C, const float *W, const float *b,
//                          int s, int e, double *out_gradW, double *out_gradb, int &out_count,
//                          int *out_core_counts, int num_cores) {
//     // We'll compute logits -> probs -> errs (probs - onehot)
//     vector<double> logits(C), probs(C), errs(C);
//     size_t WC = (size_t)d * (size_t)C;

//     // zero output buffers
//     for (size_t i=0;i<WC;++i) out_gradW[i] = 0.0;
//     for (int j=0;j<C;++j) out_gradb[j] = 0.0;
//     for (int ci=0; ci<num_cores; ++ci) out_core_counts[ci] = 0;

//     int cnt = 0;
//     for (int i=s;i<e;++i) {
//         // which CPU
//         int cur_cpu = sched_getcpu();
//         if (cur_cpu >=0 && cur_cpu < num_cores) out_core_counts[cur_cpu]++;

//         int yi = y_raw[i];
//         int base = i * d;

//         // compute logits by scanning features (skip zeros)
//         fill(logits.begin(), logits.end(), 0.0);
//         for (int k=0;k<d;++k) {
//             float xv = X_raw[base + k];
//             if (xv == 0.0f) continue;
//             int wrow = k * C;
//             // accumulate contribution of feature k onto all classes j
//             // W[wrow + j] is contiguous over j
//             for (int j=0;j<C;++j) logits[j] += (double)xv * (double)W[wrow + j];
//         }
//         for (int j=0;j<C;++j) logits[j] += (double)b[j];

//         // softmax -> probs
//         softmax(logits, probs);

//         // compute errs = probs - onehot(yi)
//         for (int j=0;j<C;++j) {
//             errs[j] = probs[j] - (j==yi ? 1.0 : 0.0);
//             out_gradb[j] += errs[j]; // bias gradient accumulates per class
//         }

//         // Now accumulate gradW in cache-friendly order:
//         // iterate features k (skipping zeros), and for each feature update contiguous block out_gradW[k*C + 0..C-1]
//         for (int k=0;k<d;++k) {
//             float xv = X_raw[base + k];
//             if (xv == 0.0f) continue;
//             size_t wrow = (size_t)k * (size_t)C;
//             // inner loop over j writes contiguous memory out_gradW[wrow + j]
//             for (int j=0;j<C;++j) {
//                 out_gradW[wrow + j] += (double)xv * errs[j];
//             }
//         }

//         ++cnt;
//     }
//     out_count = cnt;
// }

// void train_threaded_shards_v2(const vector<float> &X_flat, const vector<int> &y, int n, int d, int C,
//                            int epochs, int batch_size_unused, double lr, int n_threads,
//                            bool pin_threads, int start_core, bool use_fifo,
//                            vector<float> &W_out, vector<float> &b_out, double &time_s,
//                            const string &metrics_csv, const string &baseline_csv) {
//     vector<float> W(d * C, 0.0f), b(C, 0.0f);
//     const float *X_raw = X_flat.data();
//     const int *y_raw = y.data();

//     int num_cores = (int)thread::hardware_concurrency();
//     int workers = max(1, min(n_threads, n));
//     size_t WC = (size_t)d * (size_t)C;

//     // per-worker buffers
//     vector<double*> gradW_workers(workers, nullptr);
//     vector<double*> gradb_workers(workers, nullptr);
//     vector<int> counts(workers, 0);
//     // core hist arrays per worker
//     vector<int*> core_hist(workers, nullptr);

//     for (int t=0;t<workers;++t) {
//         gradW_workers[t] = alloc_aligned_doubles(WC);
//         gradb_workers[t] = alloc_aligned_doubles(C);
//         core_hist[t] = (int*)aligned_alloc(64, sizeof(int)*num_cores);
//         if (!gradW_workers[t] || !gradb_workers[t] || !core_hist[t]) { cerr << "alloc failed\n"; exit(1); }
//     }

//     ofstream mf(metrics_csv);
//     // CSV header with no stray spaces; extra fields worker_times_s, worker_samples, core_dist_hist (semicolon-separated)
//     mf << "epoch,epoch_time_s,samples,samples_per_s,cpu_user_s,cpu_sys_s,cpu_util_pct,rss_kb,shm_free_kb,";
//     mf << "gradW_l2,gradb_l2,W_l2,b_l2,worker_times_s,worker_samples,core_dist_hist\n";
//     mf.flush();

//     // optional baseline reading: read average epoch_time_s from baseline csv (first col epoch_time_s)
//     double baseline_epoch_time_avg = 0.0;
//     int baseline_epochs = 0;
//     if (!baseline_csv.empty()) {
//         ifstream bf(baseline_csv);
//         if (bf.is_open()) {
//             string hdr; getline(bf, hdr);
//             string ln;
//             while (getline(bf, ln)) {
//                 if (ln.empty()) continue;
//                 stringstream ss(ln);
//                 string tok;
//                 // first token is epoch
//                 if (!getline(ss, tok, ',')) continue;
//                 // second token expected epoch_time_s
//                 if (!getline(ss, tok, ',')) continue;
//                 double t = atof(tok.c_str());
//                 baseline_epoch_time_avg += t;
//                 baseline_epochs++;
//             }
//             if (baseline_epochs>0) baseline_epoch_time_avg /= baseline_epochs;
//             bf.close();
//         } else {
//             cerr << "Warning: unable to open baseline CSV: " << baseline_csv << "\n";
//         }
//     }

//     auto t0 = Clock::now();

//     for (int ep=0; ep<epochs; ++ep) {
//         double epoch_wall_t0 = now_seconds();
//         double cpu_user_t0, cpu_sys_t0; get_proc_rusage(cpu_user_t0, cpu_sys_t0);

//         // compute shards
//         vector<pair<int,int>> shards(workers);
//         for (int t=0;t<workers;++t) {
//             int s = (int)((long long)n * t / workers);
//             int e = (int)((long long)n * (t+1) / workers);
//             shards[t] = {s,e};
//             // clear per-worker buffers and core_hist
//             for (size_t i=0;i<WC;++i) gradW_workers[t][i] = 0.0;
//             for (int j=0;j<C;++j) gradb_workers[t][j] = 0.0;
//             for (int ci=0; ci<num_cores; ++ci) core_hist[t][ci] = 0;
//             counts[t] = 0;
//         }

//         // spawn threads and record per-worker wall time
//         vector<double> worker_time_s(workers, 0.0);
//         vector<thread> pool;
//         for (int t=0;t<workers;++t) {
//             pool.emplace_back([&, t]() {
//                 if (pin_threads) {
//                     cpu_set_t cpus;
//                     CPU_ZERO(&cpus);
//                     int core = (start_core + t) % max(1, num_cores);
//                     CPU_SET(core, &cpus);
//                     pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpus);
//                 }
//                 if (use_fifo) {
//                     struct sched_param schp; schp.sched_priority = 80;
//                     pthread_setschedparam(pthread_self(), SCHED_FIFO, &schp);
//                 }
//                 double wt0 = now_seconds();
//                 worker_compute_grad_and_corehist(X_raw, y_raw, d, C, W.data(), b.data(),
//                                     shards[t].first, shards[t].second,
//                                     gradW_workers[t], gradb_workers[t], counts[t],
//                                     core_hist[t], num_cores);
//                 double wt1 = now_seconds();
//                 worker_time_s[t] = wt1 - wt0;
//             });
//         }
//         for (auto &th : pool) th.join();

//         // reduce
//         vector<double> total_gradW(WC, 0.0);
//         vector<double> total_gradb(C, 0.0);
//         int total_samples = 0;
//         // combine core histograms
//         vector<int> combined_core_hist(num_cores, 0);
//         for (int t=0;t<workers;++t) {
//             for (size_t idx=0; idx<WC; ++idx) total_gradW[idx] += gradW_workers[t][idx];
//             for (int j=0;j<C; ++j) total_gradb[j] += gradb_workers[t][j];
//             total_samples += counts[t];
//             for (int ci=0; ci<num_cores; ++ci) combined_core_hist[ci] += core_hist[t][ci];
//         }
//         if (total_samples == 0) total_samples = n;

//         double gradW_l2 = l2_norm_double(total_gradW);
//         double gradb_l2 = l2_norm_double(total_gradb);
//         double W_l2 = l2_norm_float(W);
//         double b_l2 = l2_norm_float(b);

//         // update parameters
//         for (size_t idx=0; idx<WC; ++idx) W[idx] -= (float)(lr * (total_gradW[idx] / total_samples));
//         for (int j=0;j<C;++j) b[j] -= (float)(lr * (total_gradb[j] / total_samples));

//         double epoch_wall_t1 = now_seconds();
//         double cpu_user_t1, cpu_sys_t1; get_proc_rusage(cpu_user_t1, cpu_sys_t1);
//         double wall = epoch_wall_t1 - epoch_wall_t0;
//         double cpu_user = cpu_user_t1 - cpu_user_t0;
//         double cpu_sys = cpu_sys_t1 - cpu_sys_t0;
//         double cpu_used = cpu_user + cpu_sys;
//         double cpu_util_pct = 100.0 * (cpu_used / (wall * max(1, workers)) );
//         long rss_kb = get_rss_kb();
//         long shm_free_kb = get_shm_free_kb();
//         double samples_per_s = (double)total_samples / max(1e-12, wall);

//         // serialize worker arrays for CSV fields
//         auto join_double_vec = [&](const vector<double> &v)->string{
//             string s;
//             for (size_t i=0;i<v.size();++i){
//                 if (i) s.push_back(';');
//                 char buf[64];
//                 snprintf(buf, sizeof(buf), "%.6f", v[i]);
//                 s += buf;
//             }
//             return s;
//         };
//         auto join_int_vec = [&](const vector<int> &v)->string{
//             string s;
//             for (size_t i=0;i<v.size();++i){
//                 if (i) s.push_back(';');
//                 s += to_string(v[i]);
//             }
//             return s;
//         };
//         // worker_samples vector
//         vector<int> worker_samples_vec(workers);
//         for (int t=0;t<workers;++t) worker_samples_vec[t] = counts[t];
//         // combined core histogram string
//         vector<int> combined_core_hist_vec(num_cores);
//         for (int ci=0; ci<num_cores; ++ci) combined_core_hist_vec[ci] = combined_core_hist[ci];

//         // log
//         printf("Epoch %d/%d - threaded workers=%d wall=%.3f s samples=%d samples/s=%.1f cpu_user=%.3f sys=%.3f cpu_util=%.1f%% rss=%ld KB shm_free=%ld KB\n",
//                ep+1, epochs, workers, wall, total_samples, samples_per_s, cpu_user, cpu_sys, cpu_util_pct, rss_kb, shm_free_kb);

//         mf << (ep+1) << "," << wall << "," << total_samples << "," << samples_per_s << "," << cpu_user << "," << cpu_sys << "," << cpu_util_pct << "," << rss_kb << "," << shm_free_kb << ",";
//         mf << gradW_l2 << "," << gradb_l2 << "," << W_l2 << "," << b_l2 << ",";
//         mf << join_double_vec(worker_time_s) << "," << join_int_vec(worker_samples_vec) << "," << join_int_vec(combined_core_hist_vec) << "\n";
//         mf.flush();
//     } // end epochs

//     auto t1 = Clock::now();
//     time_s = chrono::duration<double>(t1 - t0).count();

//     // if baseline provided, compute aggregated speedup/efficiency and print
//     if (baseline_epoch_time_avg > 0.0) {
//         double my_avg_epoch_time = time_s / (double)max(1, (int)0 + 1); // not precise across epochs, but we can recompute by reading CSV
//         ifstream mf_in(metrics_csv);
//         string hdr; getline(mf_in,hdr);
//         double sum_t=0.0; int cnt=0;
//         string ln;
//         while (getline(mf_in, ln)) {
//             if (ln.empty()) continue;
//             stringstream ss(ln);
//             string tok;
//             if (!getline(ss,tok,',')) continue; // epoch
//             if (!getline(ss,tok,',')) continue; // epoch_time_s
//             double et = atof(tok.c_str());
//             sum_t += et; cnt++;
//         }
//         if (cnt>0) my_avg_epoch_time = sum_t / cnt;
//         double speedup = baseline_epoch_time_avg / my_avg_epoch_time;
//         double efficiency = speedup / (double)workers;
//         printf("Baseline avg epoch_time_s=%.6f — this run avg epoch_time_s=%.6f => speedup=%.4fx, efficiency=%.2f%%\n",
//                baseline_epoch_time_avg, my_avg_epoch_time, speedup, efficiency*100.0);
//     }

//     // free
//     for (int t=0;t<workers;++t) {
//         free(gradW_workers[t]);
//         free(gradb_workers[t]);
//         free(core_hist[t]);
//     }
//     W_out.swap(W);
//     b_out.swap(b);
// }

// // ---------------------- sequential instrumented (unchanged except inner update optimized) ----------------------
// void train_sequential_instrumented(const vector<float> &X_flat, const vector<int> &y, int n, int d, int C,
//                       int epochs, int batch_size, double lr,
//                       vector<float> &W_out, vector<float> &b_out, double &time_s, const string &metrics_csv, const string &baseline_csv) {
//     vector<float> W(d * C, 0.0f);
//     vector<float> b(C, 0.0f);
//     vector<double> logits(C), probs(C), errs(C);

//     ofstream mf(metrics_csv);
//     mf << "epoch,epoch_time_s,samples,samples_per_s,cpu_user_s,cpu_sys_s,cpu_util_pct,rss_kb,shm_free_kb,gradW_l2,gradb_l2,W_l2,b_l2\n";
//     mf.flush();

//     auto t0 = Clock::now();
//     for (int ep=0; ep<epochs; ++ep) {
//         double epoch_wall_t0 = now_seconds();
//         double cpu_user_t0, cpu_sys_t0; get_proc_rusage(cpu_user_t0, cpu_sys_t0);

//         vector<double> total_grad_W(d * C, 0.0);
//         vector<double> total_grad_b(C, 0.0);
//         int total_samples = 0;
//         for (int s=0; s < n; s += batch_size) {
//             int e = min(n, s + batch_size);
//             for (int i=s; i<e; ++i) {
//                 int yi = y[i];
//                 int base = i * d;

//                 // compute logits by scanning features (sparse-friendly)
//                 fill(logits.begin(), logits.end(), 0.0);
//                 for (int k=0;k<d;++k) {
//                     float xv = X_flat[base + k];
//                     if (xv == 0.0f) continue;
//                     size_t wrow = (size_t)k * (size_t)C;
//                     for (int j=0;j<C;++j) logits[j] += (double)xv * (double)W[wrow + j];
//                 }
//                 for (int j=0;j<C;++j) logits[j] += (double)b[j];

//                 // softmax
//                 softmax(logits, probs);

//                 // compute errs and bias gradient
//                 for (int j=0;j<C;++j) {
//                     errs[j] = probs[j] - (j==yi ? 1.0 : 0.0);
//                     total_grad_b[j] += errs[j];
//                 }

//                 // accumulate feature-major, contiguous writes over classes
//                 for (int k=0;k<d;++k) {
//                     float xv = X_flat[base + k];
//                     if (xv == 0.0f) continue;
//                     size_t wrow = (size_t)k * (size_t)C;
//                     for (int j=0;j<C;++j) total_grad_W[wrow + j] += (double)xv * errs[j];
//                 }

//                 ++total_samples;
//             }
//         }
//         if (total_samples == 0) total_samples = n;

//         double gradW_l2 = l2_norm_double(total_grad_W);
//         double gradb_l2 = l2_norm_double(total_grad_b);
//         double W_l2 = l2_norm_float(W);
//         double b_l2 = l2_norm_float(b);

//         for (int idx=0; idx<d*C; ++idx) W[idx] -= (float)(lr * (total_grad_W[idx] / total_samples));
//         for (int j=0;j<C;++j) b[j] -= (float)(lr * (total_grad_b[j] / total_samples));

//         double epoch_wall_t1 = now_seconds();
//         double cpu_user_t1, cpu_sys_t1; get_proc_rusage(cpu_user_t1, cpu_sys_t1);
//         double wall = epoch_wall_t1 - epoch_wall_t0;
//         double cpu_user = cpu_user_t1 - cpu_user_t0;
//         double cpu_sys = cpu_sys_t1 - cpu_sys_t0;
//         double cpu_used = cpu_user + cpu_sys;
//         double cpu_util_pct = 100.0 * (cpu_used / (wall * 1));
//         long rss_kb = get_rss_kb();
//         long shm_free_kb = get_shm_free_kb();
//         double samples_per_s = (double)total_samples / max(1e-12, wall);

//         printf("Epoch %d/%d - sequential wall=%.3f s samples=%d samples/s=%.1f cpu_user=%.3f sys=%.3f cpu_util=%.1f%% rss=%ld KB shm_free=%ld KB\n",
//                ep+1, epochs, wall, total_samples, samples_per_s, cpu_user, cpu_sys, cpu_util_pct, rss_kb, shm_free_kb);

//         mf << (ep+1) << "," << wall << "," << total_samples << "," << samples_per_s << "," << cpu_user << "," << cpu_sys << "," << cpu_util_pct << "," << rss_kb << "," << shm_free_kb << "," << gradW_l2 << "," << gradb_l2 << "," << W_l2 << "," << b_l2 << "\n";
//         mf.flush();
//     }
//     auto t1 = Clock::now();
//     time_s = chrono::duration<double>(t1 - t0).count();
//     W_out.swap(W);
//     b_out.swap(b);

//     if (!baseline_csv.empty()) {
//         ifstream bf(baseline_csv);
//         if (bf.is_open()) {
//             string hdr; getline(bf,hdr);
//             string ln; double sum=0.0; int cnt=0;
//             while (getline(bf,ln)) {
//                 if (ln.empty()) continue;
//                 stringstream ss(ln);
//                 string tok;
//                 if (!getline(ss,tok,',')) continue;
//                 if (!getline(ss,tok,',')) continue;
//                 double et = atof(tok.c_str());
//                 sum += et; cnt++;
//             }
//             if (cnt>0) {
//                 double baseline_avg = sum/cnt;
//                 ifstream mf_in(metrics_csv);
//                 string h2; getline(mf_in,h2);
//                 double sum2=0.0; int cnt2=0;
//                 while (getline(mf_in,ln)) {
//                     if (ln.empty()) continue;
//                     stringstream ss(ln);
//                     string tok;
//                     if (!getline(ss,tok,',')) continue;
//                     if (!getline(ss,tok,',')) continue;
//                     double et = atof(tok.c_str());
//                     sum2 += et; cnt2++;
//                 }
//                 if (cnt2>0) {
//                     double myavg = sum2/cnt2;
//                     double speedup = baseline_avg / myavg;
//                     double efficiency = speedup / 1.0;
//                     printf("[sequential baseline requested] baseline=%.6f myavg=%.6f speedup=%.4fx eff=%.2f%%\n", baseline_avg, myavg, speedup, efficiency*100.0);
//                 }
//             }
//         }
//     }
// }

// // ---------------------- main ----------------------
// int main(int argc, char** argv) {
//     if (argc < 11) {
//         cerr << "Usage: " << argv[0] << " train.csv test.csv epochs batch_size lr backend nworkers pin start_core metrics.csv [baseline_metrics.csv]\n";
//         cerr << "backend: sequential | threaded\n";
//         return 1;
//     }
//     string train_csv = argv[1];
//     string test_csv = argv[2];
//     int epochs = stoi(argv[3]);
//     int batch_size = stoi(argv[4]);
//     double lr = stod(argv[5]);
//     string backend = argv[6];
//     int nworkers = stoi(argv[7]);
//     int pin = stoi(argv[8]);
//     int start_core = stoi(argv[9]);
//     string metrics_csv = argv[10];
//     string baseline_csv = (argc >= 12) ? argv[11] : string("");

//     vector<float> X_train_flat; X_train_flat.reserve(60000*784);
//     vector<int> y_train; y_train.reserve(60000);
//     vector<float> X_test_flat; X_test_flat.reserve(10000*784);
//     vector<int> y_test; y_test.reserve(10000);

//     int n_train=0, d_train=0;
//     if (!load_fashion_csv(train_csv, X_train_flat, y_train, n_train, d_train)) {
//         cerr << "Failed to load train CSV\n"; return 1;
//     }
//     int n_test=0, d_test=0;
//     if (!load_fashion_csv(test_csv, X_test_flat, y_test, n_test, d_test)) {
//         cerr << "Failed to load test CSV\n"; return 1;
//     }
//     if (d_train != d_test) {
//         cerr << "Train/test feature dimension mismatch: " << d_train << " vs " << d_test << "\n";
//         return 1;
//     }
//     int d = d_train;

//     int C = 0;
//     for (int lab : y_train) if (lab+1 > C) C = lab+1;
//     if (C <= 0) { cerr << "No classes found in train labels\n"; return 1; }

//     printf("Loaded train=%d samples, test=%d samples, d=%d, classes=%d\n", n_train, n_test, d, C);

//     vector<float> W; vector<float> b;
//     double time_s = 0.0;

//     bool pin_threads = pin != 0;
//     bool use_fifo = false;

//     if (backend == "sequential") {
//         train_sequential_instrumented(X_train_flat, y_train, n_train, d, C, epochs, batch_size, lr, W, b, time_s, metrics_csv, baseline_csv);
//     } else if (backend == "threaded") {
//         train_threaded_shards_v2(X_train_flat, y_train, n_train, d, C, epochs, batch_size, lr, nworkers, pin_threads, start_core, use_fifo, W, b, time_s, metrics_csv, baseline_csv);
//     }
//     else {
//         cerr << "Unknown backend: " << backend << "\n";
//         return 1;
//     }

//     printf("Training done. total_time=%.3f s\n", time_s);

//     // Evaluate on test
//     vector<int> preds = predict(W, b, X_test_flat, n_test, d, C);
//     int correct = 0;
//     for (int i=0;i<n_test;++i) if (preds[i] == y_test[i]) ++correct;
//     double acc = 100.0 * (double)correct / n_test;
//     printf("Test accuracy: %.3f%% (%d/%d)\n", acc, correct, n_test);

//     return 0;
// }
