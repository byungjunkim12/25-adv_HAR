#pragma once

#include <Eigen/Dense>
#include <vector>
#include <string>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

/**
 * RL Policy Network for perturbation signal generation.
 *
 * Architecture (4-layer MLP):
 *   Linear(520→200) → Tanh → Linear(200→200) → Tanh →
 *   Linear(200→200) → Tanh → Linear(200→104)  [no activation on output]
 *
 * Input:  5 timesteps of 104-dim CSI observations (flattened to 520)
 * Output: delta_freq[N_TX][N_SC] = 104
 *
 * Weights loaded from CSV (policy_weights.csv).
 */

struct PolicyLayer {
    Eigen::MatrixXf W;  // [out_dim, in_dim]
    Eigen::VectorXf b;  // [out_dim]
};

class PolicyNetwork {
public:
    static constexpr int NUM_TIMESTEPS = 5;
    static constexpr int OBS_DIM = 104;       // per-timestep observation
    static constexpr int INPUT_DIM = 520;     // NUM_TIMESTEPS * OBS_DIM
    static constexpr int HIDDEN_DIM = 200;
    static constexpr int OUTPUT_DIM = 104;    // N_TX * N_SC
    static constexpr int NUM_LAYERS = 4;

    PolicyNetwork() : output_scale_(0.0f) {
        // Initialize state history buffer to zeros
        state_history_.resize(NUM_TIMESTEPS);
        for (auto& s : state_history_)
            s = Eigen::VectorXf::Zero(OBS_DIM);

        printf("[Policy] Initialized (output_scale=%.1f, no perturbation until enabled)\n",
               output_scale_);
    }

    /**
     * Load weights from CSV file.
     * Format:
     *   num_layers,4
     *   net.X.weight,<rows>,<cols>
     *   <rows lines of comma-separated values>
     *   net.X.bias,<size>
     *   <one line of comma-separated values>
     */
    bool load_csv(const std::string& path) {
        std::ifstream fin(path);
        if (!fin.is_open()) {
            fprintf(stderr, "[Policy] Failed to open %s\n", path.c_str());
            return false;
        }

        std::string line;

        // First line: num_layers,4
        if (!std::getline(fin, line)) return false;

        layers_.clear();
        layers_.resize(NUM_LAYERS);

        for (int layer = 0; layer < NUM_LAYERS; ++layer) {
            // Weight header: net.X.weight,<rows>,<cols>
            if (!std::getline(fin, line)) {
                fprintf(stderr, "[Policy] Unexpected EOF at layer %d weight header\n", layer);
                return false;
            }
            int rows, cols;
            if (!parse_matrix_header(line, rows, cols)) {
                fprintf(stderr, "[Policy] Bad weight header: %s\n", line.c_str());
                return false;
            }

            layers_[layer].W.resize(rows, cols);
            for (int r = 0; r < rows; ++r) {
                if (!std::getline(fin, line)) {
                    fprintf(stderr, "[Policy] Unexpected EOF at layer %d weight row %d\n", layer, r);
                    return false;
                }
                std::istringstream iss(line);
                std::string val;
                for (int c = 0; c < cols; ++c) {
                    if (!std::getline(iss, val, ',')) {
                        fprintf(stderr, "[Policy] Not enough cols at layer %d row %d\n", layer, r);
                        return false;
                    }
                    layers_[layer].W(r, c) = std::stof(val);
                }
            }

            // Bias header: net.X.bias,<size>
            if (!std::getline(fin, line)) {
                fprintf(stderr, "[Policy] Unexpected EOF at layer %d bias header\n", layer);
                return false;
            }
            int bsize;
            if (!parse_bias_header(line, bsize)) {
                fprintf(stderr, "[Policy] Bad bias header: %s\n", line.c_str());
                return false;
            }

            layers_[layer].b.resize(bsize);
            if (!std::getline(fin, line)) {
                fprintf(stderr, "[Policy] Unexpected EOF at layer %d bias values\n", layer);
                return false;
            }
            std::istringstream biss(line);
            std::string val;
            for (int i = 0; i < bsize; ++i) {
                if (!std::getline(biss, val, ',')) {
                    fprintf(stderr, "[Policy] Not enough bias values at layer %d\n", layer);
                    return false;
                }
                layers_[layer].b(i) = std::stof(val);
            }

            printf("[Policy] Loaded layer %d: W(%d,%d) b(%d)\n",
                   layer, rows, cols, bsize);
        }

        printf("[Policy] All %d layers loaded from %s\n", NUM_LAYERS, path.c_str());
        return true;
    }

    /**
     * Push a new 104-dim CSI observation into the rolling state buffer.
     * Oldest timestep is dropped.
     */
    void push_observation(const Eigen::VectorXf& obs) {
        // Shift left: drop oldest (index 0), append new at end
        for (int i = 0; i < NUM_TIMESTEPS - 1; ++i)
            state_history_[i] = state_history_[i + 1];
        state_history_[NUM_TIMESTEPS - 1] = obs;
    }

    /**
     * Forward pass through the policy network.
     * Uses the current state_history_ (5 × 104 = 520) as input.
     * Output is scaled by output_scale_ (default 0.0 = no perturbation).
     */
    void forward(float (&delta_out)[2][52]) {
        if (layers_.size() != NUM_LAYERS) {
            fprintf(stderr, "[Policy] Weights not loaded, outputting zeros\n");
            std::memset(delta_out, 0, sizeof(float) * OUTPUT_DIM);
            return;
        }

        // Flatten state history into input vector
        Eigen::VectorXf x(INPUT_DIM);
        for (int t = 0; t < NUM_TIMESTEPS; ++t)
            x.segment(t * OBS_DIM, OBS_DIM) = state_history_[t];

        // Forward pass: Tanh on hidden layers, no activation on output
        for (int i = 0; i < NUM_LAYERS; ++i) {
            x = layers_[i].W * x + layers_[i].b;
            if (i < NUM_LAYERS - 1) {
                x = x.array().tanh();
            }
        }

        // Scale output (0.0 = disabled)
        x *= output_scale_;

        // Reshape to delta_out[N_TX][N_SC]
        int idx = 0;
        for (int t = 0; t < 2; ++t)
            for (int s = 0; s < 52; ++s)
                delta_out[t][s] = x(idx++);
    }

    void set_output_scale(float scale) {
        output_scale_ = scale;
        printf("[Policy] output_scale set to %.4f\n", scale);
    }

    float get_output_scale() const { return output_scale_; }

private:
    std::vector<PolicyLayer> layers_;
    std::vector<Eigen::VectorXf> state_history_;  // rolling buffer [NUM_TIMESTEPS][OBS_DIM]
    float output_scale_;

    bool parse_matrix_header(const std::string& line, int& rows, int& cols) {
        // "net.X.weight,200,520"
        std::istringstream iss(line);
        std::string tok;
        if (!std::getline(iss, tok, ',')) return false;  // "net.X.weight"
        if (!std::getline(iss, tok, ',')) return false;  rows = std::stoi(tok);
        if (!std::getline(iss, tok, ',')) return false;  cols = std::stoi(tok);
        return true;
    }

    bool parse_bias_header(const std::string& line, int& size) {
        // "net.X.bias,200"
        std::istringstream iss(line);
        std::string tok;
        if (!std::getline(iss, tok, ',')) return false;  // "net.X.bias"
        if (!std::getline(iss, tok, ',')) return false;  size = std::stoi(tok);
        return true;
    }
};
