#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <ctime> 
#include <cmath>
#include <cerrno>
#include <sstream>
#include <iostream>

#include <filesystem>
#include <uhd/utils/thread.hpp>
#include <uhd/utils/safe_main.hpp>
#include <uhd/utils/static.hpp>
#include <uhd/usrp/multi_usrp.hpp>
#include <uhd/exception.hpp>
#include <uhd/types/time_spec.hpp>
#include <uhd/types/stream_cmd.hpp>
#include <uhd/transport/udp_simple.hpp>
#include <uhd/types/tune_request.hpp>
#include <boost/algorithm/string.hpp>
#include <boost/program_options.hpp>
#include <boost/algorithm/string/join.hpp>
#include <boost/property_tree/ptree.hpp>
#include <boost/property_tree/json_parser.hpp>

#include "shared.h"
#include "shared_state.h"
#include "policy.h"
#include "kiss_fft.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <boost/program_options.hpp>
using namespace std;
namespace po = boost::program_options;

const std::vector<std::string> tx_addrs = {
    "addr=10.10.24.1",
    //"addr=10.10.24.2",
    "addr=10.10.24.3",
    "addr=10.10.24.4",
    "addr=10.10.24.5",
    "addr=10.10.24.6",
    "addr=10.10.24.7",
    "addr=10.10.24.8",
    //"addr=10.10.23.11",
    //"addr=10.10.23.12",
    //"addr=10.10.23.13",
    "addr=10.10.23.14",
    "addr=10.10.23.15",
    //"addr=10.10.23.16",
    //"addr=10.10.23.17",
    "addr=10.10.23.18"
};

static void load_config_json(
    const std::string& path,
    int& mimo, int& modOrder, int& seed,
    long& sample_rate, long& schedule_size, long& schedules_at_once,
    long& future_us, double& start_time,
    std::string& base_path,
    std::vector<std::string>& tx_ip_addrs,
    std::vector<std::string>& iq_files,
    float& attAmpRatio, float& output_scale,
    int& preamble_offset)
{
    using boost::property_tree::ptree;
    ptree pt;
    boost::property_tree::read_json(path, pt);

    if (auto v = pt.get_optional<int>("mimo")) mimo = *v;
    if (auto v = pt.get_optional<int>("modOrder")) modOrder = *v;
    if (auto v = pt.get_optional<int>("seed")) seed = *v;

    if (auto v = pt.get_optional<long>("sample_rate")) sample_rate = *v;
    if (auto v = pt.get_optional<long>("schedule_size")) schedule_size = *v;
    if (auto v = pt.get_optional<long>("schedules_at_once")) schedules_at_once = *v;
    if (auto v = pt.get_optional<long>("future_us")) future_us = *v;

    if (auto v = pt.get_optional<double>("start_time")) start_time = *v;
    if (auto v = pt.get_optional<std::string>("base_path")) base_path = *v;

    // tx_ip: ["addr=..", ...]
    if (auto child = pt.get_child_optional("tx_ip")) {
        tx_ip_addrs.clear();
        for (const auto& kv : *child) {
            tx_ip_addrs.push_back(kv.second.get_value<std::string>());
        }
    }

    // iq_files: ["file0.iq", "file1.iq", ...]
    // When present, these are used instead of auto-generated filenames.
    // Paths are relative to base_path unless absolute.
    if (auto child = pt.get_child_optional("iq_files")) {
        iq_files.clear();
        for (const auto& kv : *child) {
            iq_files.push_back(kv.second.get_value<std::string>());
        }
    }

    if (auto v = pt.get_optional<float>("attAmpRatio")) attAmpRatio = *v;
    if (auto v = pt.get_optional<float>("output_scale")) output_scale = *v;
    if (auto v = pt.get_optional<int>("preamble_offset")) preamble_offset = *v;
}

vector<shared_ptr<Radio>> mimo_setup_with_addrs(
    const vector<string>& addrs, int nstream, int seed, int modOrder,
    double sample_rate, long schedule_size, long schedules_at_once,
    const std::string& base_path, const std::vector<std::string>& iq_files)
{
    if (nstream < 1) {
        cerr << "mimo (nstream) must be >= 1\n";
        return {};
    }

    const int num_usrp = (nstream + 1) / 2; // ceil(nstream/2)
    if (num_usrp > (int)addrs.size()) {
        cerr << "Need " << num_usrp << " USRPs for nstream=" << nstream
             << " but only " << addrs.size() << " IPs provided\n";
        return {};
    }

    // Resolve IQ file path for a given TX stream index
    auto make_path = [&](int tx_stream) -> std::string {
        std::filesystem::path p;
        if (!iq_files.empty() && tx_stream < (int)iq_files.size()) {
            // Use explicit filename from config
            p = iq_files[tx_stream];
        } else {
            // Fall back to auto-generated naming
            std::ostringstream oss;
            oss << "wlan_nMIMO_" << nstream
                << "_modOrder_" << modOrder
                << "_SEED_" << seed
                << "_TX_" << tx_stream << ".iq";
            p = oss.str();
        }
        // If relative, prepend base_path
        if (p.is_relative()) {
            p = std::filesystem::path(base_path) / p;
        }
        return p.string();
    };

    vector<Radio> radios;
    int num_samples = -1;

    for (int dev = 0; dev < num_usrp; dev++) {
        BuildRadio br;
        br.set_device_addr(addrs[dev]);
        br.set_is_tx(true);
        br.set_sample_rate(sample_rate);

        const int s0 = 2 * dev;
        const int s1 = 2 * dev + 1;

        string path0 = make_path(s0);
        cout << "Reading: " << path0 << "\n";
        auto iq0 = read_iq(path0);
        int n0 = (int)iq0.size();

        if (num_samples < 0) num_samples = n0;
        if (n0 != num_samples) {
            cerr << "Sample count mismatch at TX_" << s0
                 << " (" << n0 << " vs " << num_samples << ")\n";
            return {};
        }

        vector<string> files;
        files.push_back(path0);

        // ch1 exists only if we have enough streams
        if (s1 < nstream) {
            string path1 = make_path(s1);
            cout << "Reading: " << path1 << "\n";
            auto iq1 = read_iq(path1);
            int n1 = (int)iq1.size();

            if (n1 != num_samples) {
                cerr << "Sample count mismatch at TX_" << s1
                     << " (" << n1 << " vs " << num_samples << ")\n";
                return {};
            }
            files.push_back(path1);
        }

        br.set_iq_files(files);
        br.set_device_name("TX" + to_string(dev + 1));
        br.set_channels((int)files.size());   // 1 or 2
        radios.push_back(br.build());
    }

    vector<shared_ptr<Radio>> out;
    out.reserve(radios.size());
    for (auto& r : radios) out.push_back(make_shared<Radio>(r));
    return out;
}

vector<string> mimo_config(int mimo, int seed, int modOrder, const std::string& base_path) {
    auto make_path = [&](int tx) {
	std::filesystem::path p(base_path);
        std::ostringstream oss;
        oss << "/home/native/paramax_ORBIT/data/USRP_input/"
            << "wlan_nMIMO_" << mimo
            << "_modOrder_" << modOrder
            << "_SEED_" << seed
            << "_TX_" << tx << ".iq";
	return (p / oss.str()).string();
    };

    vector<string> out;
    out.reserve(mimo);
    for(int i = 0; i < mimo; i++) {
        string ip = tx_addrs[i];
        string iq_f = make_path(i);
        ostringstream line;
        line << "\t" << ip << " - " << iq_f;
        out.emplace_back(line.str());
    }
    return out;
}

vector<shared_ptr<Radio>> ip_setup(const vector<pair<string, vector<string>>>& radio_specs,
                                  double sample_rate, long schedule_size, long schedules_at_once,
                                  string base_path) {
    if (radio_specs.empty()) {
        cerr << "Error: No radio configurations provided" << endl;
        return {};
    }
    for(size_t i = 0; i < radio_specs.size(); i++) {
        const auto& spec = radio_specs[i];
        cout << "\tTX" << i+1 << endl; 
        cout << "\t-IP: " << spec.first << endl;
        cout << "\t-IQ Files: " << endl;
        for(const auto& iq_file : spec.second) {
            cout << "\t  " << iq_file << endl;
        }
    }
    vector<Radio> radios;
    
    for(size_t i = 0; i < radio_specs.size(); i++) {
        const auto& spec = radio_specs[i];
        const string& ip_addr = spec.first;
        const vector<string>& iq_files = spec.second;
        
        std::vector<std::string> full_iq_files;
        full_iq_files.reserve(iq_files.size());

        for (const auto& f : iq_files) {
            std::filesystem::path p(f);
            if (p.is_absolute()) {
                full_iq_files.push_back(p.string());
            } else {
                full_iq_files.push_back((std::filesystem::path(base_path) / p).string());
            }
        }

        BuildRadio br;
        br.set_device_addr(ip_addr);
        br.set_is_tx(true);
        br.set_sample_rate(sample_rate);
                
        // Set the IQ files for this radio.
        // Use the number of IQ files to determine channels.
        br.set_iq_files(full_iq_files);

        string device_name = "TX" + to_string(i+1);
        br.set_device_name(device_name);
        br.set_channels(iq_files.size());
        radios.push_back(br.build());
    }

    vector<shared_ptr<Radio>> radio_ptrs;
    for(size_t i = 0; i < radios.size(); i++) {
        radio_ptrs.push_back(make_shared<Radio>(radios[i]));
    }
    return radio_ptrs;
}

int UHD_SAFE_MAIN(int argc, char *argv[]){
    
    string config_path;
    vector<string> radio_configs;
    vector<string> tx_ip_addrs;
    vector<string> iq_files;
    long sample_rate = 4000000;
    long schedule_size = 100;
    long schedules_at_once = 1;
    long future_us = 1000; // 1 ms
    int modOrder = 1;
    int seed = 0;
    int mimo = 2;
    double start_time = 0.0;
    string base_path = "/home/native/paramax_ORBIT/data/USRP_input/";
    float attAmpRatio = 0.0f;
    float output_scale = 0.0f;
    int preamble_offset = 0;

    {
        po::options_description config_desc("Config");
        config_desc.add_options()
            ("config", po::value<std::string>(&config_path), "JSON config file path");

        po::variables_map vm_cfg;
        po::store(po::command_line_parser(argc, argv)
                      .options(config_desc)
                      .allow_unregistered()
                      .run(),
                  vm_cfg);
        po::notify(vm_cfg);

        if (!config_path.empty()) {
            config_path = "config_json/" + config_path;
            std::cerr << "[CFG] loading " << config_path << "\n";
            load_config_json(config_path,
                             mimo, modOrder, seed,
                             sample_rate, schedule_size, schedules_at_once,
                             future_us, start_time,
                             base_path, tx_ip_addrs, iq_files,
                             attAmpRatio, output_scale,
                             preamble_offset);
        }
    }

    po::options_description desc("Global options");
    desc.add_options()
        ("help", "help message")
        ("config", po::value<std::string>(&config_path), "JSON config file path")

        ("modOrder,m", po::value<int>(&modOrder)->default_value(modOrder),
            "modulation order (e.g., 1,2,4,6)")
        ("seed,s", po::value<int>(&seed)->default_value(seed),
            "seed")
        ("mimo", po::value<int>(&mimo)->default_value(mimo),
            "Total number of TX streams (nstream)")

        ("radio", po::value<std::vector<std::string>>(&radio_configs)->composing(),
            "Radio configuration: IP_ADDR,IQ_FILE[,IQ_FILE2]. Can be specified multiple times.\n"
            "Example: --radio addr=10.10.23.4,file1.iq,file2.iq")

        ("tx_ip", po::value<std::vector<std::string>>(&tx_ip_addrs)->composing(),
            "TX USRP IP (repeatable). Example: --tx_ip addr=10.10.24.3")

        ("sample_rate", po::value<long>(&sample_rate)->default_value(sample_rate),
            "Sample rate in samples per second")
        ("schedules_at_once", po::value<long>(&schedules_at_once)->default_value(1),
            "Max number of schedule batches in the USRP buffers at once")
        ("schedule_size", po::value<long>(&schedule_size)->default_value(schedule_size),
            "Schedule size in frame times")
        ("future_us", po::value<long>(&future_us)->default_value(future_us),
            "Future time in microseconds to schedule transmissions ahead")
        ("start_time", po::value<double>(&start_time)->default_value(0.0),
            "Start time in seconds");    

    po::variables_map vm;
    po::parsed_options parsed = po::command_line_parser(argc, argv)
        .options(desc)
        .allow_unregistered()
        .run();

    po::store(parsed, vm);
    po::notify(vm);

    if (vm.count("help") ) {
        cout << "Usage: transmitter [options]\n";
        cout << desc << endl;
        return ~0;
    }
    
    /* This used to be at the top of main, but I moved it here so that we
        parse arguments first. Then we can print help messages even if
        we're not on ORBIT.
    */
    bool success = uhd::set_thread_priority_safe();
    if(success){
        cout << "Set thread priority successfully." << endl;
    } else {
        cout << "Failed to set thread priority." << endl;
        return ~0;
    }
    

    cout << "Running ParaMax Transmitter with parameters:" << endl;
    cout << "  Number of USRP devices: " << tx_addrs.size() << endl;
    // cout << "  Device configurations:" << endl;
    cout << "  Sample Rate (samples per second): " << sample_rate << endl;
    cout << "  Schedule Size (in frame times): " << schedule_size << endl;
    cout << "  Schedules At Once: " << schedules_at_once << endl;
    cout << "  Future Time to Schedule (microseconds): " << future_us << endl;
    printf("  Start Time (seconds): %.9f\n", start_time);
    cout << endl;


    vector<shared_ptr<Radio>> radios;
    if(radio_configs.empty()) {
        // Use MIMO setup with predefined addresses
        vector<string> addrs = tx_ip_addrs.empty() ? tx_addrs : tx_ip_addrs;
        radios = mimo_setup_with_addrs(addrs, mimo, seed, modOrder, sample_rate,
                                       schedule_size, schedules_at_once, base_path, iq_files);           
    } else {
        // Parse radio configurations into vector of (ip_addr, iq_files) pairs
        vector<pair<string, vector<string>>> radio_specs;
        for(const auto& config : radio_configs) {
            vector<string> parts = split(config, ",");
            if(parts.size() < 2 || parts.size() > 3) {
                cerr << "Error: Radio configuration must have format IP_ADDR,IQ_FILE[,IQ_FILE2]. Got: " << config << endl;
                return ~0;
            }
            string ip_addr = parts[0];
            vector<string> iq_files(parts.begin() + 1, parts.end());
            radio_specs.push_back({ip_addr, iq_files});
        }
        
        radios = ip_setup(radio_specs, sample_rate, schedule_size, schedules_at_once, base_path);
    }
    
    if(radios.empty()) {
        cout << "No USRP devices available for transmission." << endl;
        return ~0;
    }
    

    TimeSlot tx_slot(radios);
    unique_ptr<FrameRepeater> repeater;
    repeater = make_unique<FrameRepeater>(vector<TimeSlot>{tx_slot}, schedule_size, schedules_at_once, future_us, sample_rate, start_time);
    

    cout << "Starting transmission with " << radios.size() << " USRP devices in a single timeslot..." << endl;

    // ── Shared memory open ──────────────────────────────────────────────
    int shm_fd = shm_open(SHM_NAME, O_RDWR, 0666);
    SharedState* shm = nullptr;
    if (shm_fd < 0) {
        fprintf(stderr, "[TX] WARNING: Could not open shm '%s': %s. Running without H feedback.\n",
                SHM_NAME, strerror(errno));
    } else {
        shm = reinterpret_cast<SharedState*>(
            mmap(nullptr, SHM_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, shm_fd, 0));
        if (shm == MAP_FAILED) {
            fprintf(stderr, "[TX] WARNING: mmap failed: %s. Running without H feedback.\n", strerror(errno));
            shm = nullptr;
        } else {
            printf("[TX] Shared memory opened OK.\n");
        }
    }

    // ── Deep-copy original IQ frames ────────────────────────────────────
    std::vector<std::vector<std::vector<std::complex<float>>>> orig_iq(radios.size());
    for (size_t i = 0; i < radios.size(); ++i) {
        auto fdata = radios[i]->get_frame_data();
        orig_iq[i].resize(fdata.size());
        for (size_t ch = 0; ch < fdata.size(); ++ch) {
            orig_iq[i][ch] = *fdata[ch]->frame;
        }
    }

    // ── Policy network (output_scale=0 → delta=0 until enabled) ───────
    PolicyNetwork policy;
    policy.load_csv("/root/paramax_ORBIT/data/GRAW/policy_weights.csv");
    policy.set_output_scale(output_scale);

    // ── FFT/IFFT setup for frequency-domain perturbation ────────────────
    constexpr int FFT_LEN = 64;
    // Active subcarrier indices in fftshift order (same as GNU Radio RX)
    const std::vector<int> act_bins = {
        6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,
        28,29,30,31,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,
        50,51,52,53,54,55,56,57,58
    };

    kiss_fft_cfg fft_cfg  = kiss_fft_alloc(FFT_LEN, 0, nullptr, nullptr);  // forward
    kiss_fft_cfg ifft_cfg = kiss_fft_alloc(FFT_LEN, 1, nullptr, nullptr);  // inverse

    // Measure actual LTF FFT norm from the IQ file (TX_0, LTF1)
    // This replaces the assumption that LTF bins are ±1.
    float ltf_norm;
    {
        int ltf1_off = preamble_offset + 0 * 1000 + 160 + 32;  // TX_0 LTF1 start
        std::vector<std::complex<float>> ltf_in(FFT_LEN), ltf_out(FFT_LEN);
        for (int k = 0; k < FFT_LEN; ++k)
            ltf_in[k] = orig_iq[0][0][ltf1_off + k];
        kiss_fft(fft_cfg,
                 reinterpret_cast<const kiss_fft_cpx*>(ltf_in.data()),
                 reinterpret_cast<kiss_fft_cpx*>(ltf_out.data()));
        float sum_sq = 0;
        for (int a = 0; a < N_SC; ++a)
            sum_sq += std::norm(ltf_out[act_bins[a]]);  // |bin|^2
        ltf_norm = std::sqrt(sum_sq);
        printf("[TX] Measured LTF FFT norm on active bins: %.6f (avg|bin|=%.6f)\n",
               ltf_norm, ltf_norm / std::sqrt((float)N_SC));
    }

    uint64_t frame_id = 0;
    float delta[N_TX][N_SC] = {};  // raw policy output (desired attack)

    float H_re[N_RX][N_TX][N_SC] = {};
    float H_im[N_RX][N_TX][N_SC] = {};
    bool h_valid = false;
    bool perturbation_applied = false;

    printf("[TX] attAmpRatio=%.4f output_scale=%.4f preamble_offset=%d\n",
           attAmpRatio, output_scale, preamble_offset);

    constexpr bool BYPASS_PERTURBATION = false;

    while( true ) {
        repeater->send_next();

        if (BYPASS_PERTURBATION || shm == nullptr) continue;

        frame_id++;


        // Read H whenever available
        bool h_updated = false;
        {
            pthread_mutex_lock(&shm->mutex);
            if (shm->H_ready) {
                memcpy(H_re, shm->H_real, sizeof(H_re));
                memcpy(H_im, shm->H_imag, sizeof(H_im));
                shm->H_ready = false;
                h_valid = true;
                h_updated = true;

                Eigen::VectorXf obs(PolicyNetwork::OBS_DIM);
                int oidx = 0;
                for (int t = 0; t < N_TX; ++t)
                    for (int s = 0; s < N_SC; ++s)
                        obs(oidx++) = std::sqrt(H_re[0][t][s] * H_re[0][t][s] +
                                                H_im[0][t][s] * H_im[0][t][s]);
                policy.push_observation(obs);
            }
            pthread_mutex_unlock(&shm->mutex);
        }

        // Only recompute and apply when H changes (frame stays perturbed between updates)
        if (!h_valid || (!h_updated && perturbation_applied)) continue;

        policy.forward(delta);

        // ── MRC: project desired attack onto channel across RXs ────────
        float mrc_re[N_TX][N_SC] = {};
        float mrc_im[N_TX][N_SC] = {};
        for (int tx = 0; tx < N_TX; ++tx) {
            for (int s = 0; s < N_SC; ++s) {
                float num_re = 0, den_re = 0;
                float num_im = 0, den_im = 0;
                for (int rx = 0; rx < N_RX; ++rx) {
                    num_re += H_re[rx][tx][s] * delta[tx][s];
                    den_re += H_re[rx][tx][s] * H_re[rx][tx][s];
                    num_im += H_im[rx][tx][s] * delta[tx][s];
                    den_im += H_im[rx][tx][s] * H_im[rx][tx][s];
                }
                mrc_re[tx][s] = num_re / (den_re + 1e-9f);
                mrc_im[tx][s] = num_im / (den_im + 1e-9f);
            }
        }

        // ── Normalize: scale perturbation per TX relative to actual LTF power ─
        float final_re[N_TX][N_SC] = {};
        float final_im[N_TX][N_SC] = {};

        for (int tx = 0; tx < N_TX; ++tx) {
            float norm_re = 0;
            for (int s = 0; s < N_SC; ++s)
                norm_re += mrc_re[tx][s] * mrc_re[tx][s];
            norm_re = std::sqrt(norm_re);

            if (norm_re > 1e-9f) {
                float scale_re = attAmpRatio / norm_re * ltf_norm;
                for (int s = 0; s < N_SC; ++s)
                    final_re[tx][s] = mrc_re[tx][s] * scale_re;
            }

            float norm_im = 0;
            for (int s = 0; s < N_SC; ++s)
                norm_im += mrc_im[tx][s] * mrc_im[tx][s];
            float norm_all = std::sqrt(norm_re * norm_re + norm_im);

            if (norm_all > 1e-9f) {
                float scale_im = attAmpRatio * ltf_norm / norm_all;
                for (int s = 0; s < N_SC; ++s)
                    final_im[tx][s] = mrc_im[tx][s] * scale_im;
            }
        }

        // Apply perturbation to LTF symbols ONLY per TX antenna.
        // Frame stays perturbed until next H update — no restore/reapply race.
        for (int tx = 0; tx < N_TX; ++tx) {
            int radio_idx = tx / 2;
            int ch_idx    = tx % 2;
            if (radio_idx >= (int)radios.size()) continue;

            auto fdata = radios[radio_idx]->get_frame_data();
            if (ch_idx >= (int)fdata.size()) continue;

            auto& dst = *fdata[ch_idx]->frame;
            const auto& src = orig_iq[radio_idx][ch_idx];

            // Restore entire frame from original first
            std::copy(src.begin(), src.end(), dst.begin());

            int preamble_start = preamble_offset + tx * 1000;
            int ltf_start = preamble_start + 160;
            constexpr int GI2_LEN = 32;
            int ltf1_start = ltf_start + GI2_LEN;
            int ltf2_start = ltf1_start + FFT_LEN;

            int ltf_offsets[2] = { ltf1_start, ltf2_start };
            for (int sym = 0; sym < 2; ++sym) {
                int off = ltf_offsets[sym];

                std::vector<std::complex<float>> fd_in(FFT_LEN);
                std::vector<std::complex<float>> fd_out(FFT_LEN);
                for (int k = 0; k < FFT_LEN; ++k)
                    fd_in[k] = src[off + k];

                kiss_fft(fft_cfg,
                         reinterpret_cast<const kiss_fft_cpx*>(fd_in.data()),
                         reinterpret_cast<kiss_fft_cpx*>(fd_out.data()));

                for (int a = 0; a < N_SC; ++a) {
                    int bin = act_bins[a];
                    fd_out[bin] += std::complex<float>(final_re[tx][a], final_im[tx][a]);
                }

                std::vector<std::complex<float>> td_out(FFT_LEN);
                kiss_fft(ifft_cfg,
                         reinterpret_cast<const kiss_fft_cpx*>(fd_out.data()),
                         reinterpret_cast<kiss_fft_cpx*>(td_out.data()));

                float norm = 1.0f / FFT_LEN;
                for (int k = 0; k < FFT_LEN; ++k)
                    dst[off + k] = td_out[k] * norm;
            }

            // Regenerate GI2: last 32 samples of (perturbed) LTF1
            for (int k = 0; k < GI2_LEN; ++k)
                dst[ltf_start + k] = dst[ltf1_start + FFT_LEN - GI2_LEN + k];
        }

        perturbation_applied = true;

        // Write delta and frame_id back to shared memory
        pthread_mutex_lock(&shm->mutex);
        memcpy(shm->delta_freq, delta, sizeof(delta));
        shm->delta_ready = true;
        shm->frame_id = frame_id;
        pthread_mutex_unlock(&shm->mutex);

    }

    kiss_fft_free(fft_cfg);
    kiss_fft_free(ifft_cfg);
    return 0;
}
