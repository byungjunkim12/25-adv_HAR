#pragma once

#include <Eigen/Dense>
#include <vector>
#include <cmath>
#include <cstdio>

/**
 * Simple FC inference engine for perturbation signal generation.
 *
 * Architecture:  H (flattened) → FC1+ReLU → FC2+ReLU → FC3+Tanh → δ
 *
 * Input:   H_real[N_RX][N_TX][N_SC] + H_imag[N_RX][N_TX][N_SC]  (flattened)
 * Output:  delta_freq[N_TX][N_SC]
 */
class FCInference {
public:
    FCInference(int n_rx, int n_tx, int n_sc, int hidden_dim = 256)
        : n_rx_(n_rx), n_tx_(n_tx), n_sc_(n_sc),
          input_dim_(n_rx * n_tx * n_sc * 2),   // real + imag
          hidden_dim_(hidden_dim),
          output_dim_(n_tx * n_sc)
    {
        // Initialize all weights and biases to zeros (delta=0 → no perturbation)
        W1_ = Eigen::MatrixXf::Zero(hidden_dim_, input_dim_);
        b1_ = Eigen::VectorXf::Zero(hidden_dim_);

        W2_ = Eigen::MatrixXf::Zero(hidden_dim_, hidden_dim_);
        b2_ = Eigen::VectorXf::Zero(hidden_dim_);

        W3_ = Eigen::MatrixXf::Zero(output_dim_, hidden_dim_);
        b3_ = Eigen::VectorXf::Zero(output_dim_);

        printf("[FCInference] Initialized: input=%d, hidden=%d, output=%d (all-zeros weights, delta=0)\n",
               input_dim_, hidden_dim_, output_dim_);
    }

    /**
     * Load weights from binary files.
     * Each file: row-major float32 dump matching the matrix dimensions.
     * Returns true on success.
     */
    bool load_weights(const std::string& w1_path, const std::string& b1_path,
                      const std::string& w2_path, const std::string& b2_path,
                      const std::string& w3_path, const std::string& b3_path)
    {
        return load_matrix(w1_path, W1_) && load_vector(b1_path, b1_) &&
               load_matrix(w2_path, W2_) && load_vector(b2_path, b2_) &&
               load_matrix(w3_path, W3_) && load_vector(b3_path, b3_);
    }

    /**
     * Forward pass:  x → FC1+ReLU → FC2+ReLU → FC3+Tanh → delta
     *
     * @param H_real  Channel matrix real part [N_RX][N_TX][N_SC]
     * @param H_imag  Channel matrix imag part [N_RX][N_TX][N_SC]
     * @param delta_out  Output perturbation [N_TX][N_SC], written in-place
     */
    template <int NRX, int NTX, int NSC>
    void forward(const float (&H_real)[NRX][NTX][NSC],
                 const float (&H_imag)[NRX][NTX][NSC],
                 float (&delta_out)[NTX][NSC])
    {
        // Flatten H_real and H_imag into input vector
        Eigen::VectorXf x(input_dim_);
        int idx = 0;
        for (int r = 0; r < NRX; ++r)
            for (int t = 0; t < NTX; ++t)
                for (int s = 0; s < NSC; ++s)
                    x(idx++) = H_real[r][t][s];
        for (int r = 0; r < NRX; ++r)
            for (int t = 0; t < NTX; ++t)
                for (int s = 0; s < NSC; ++s)
                    x(idx++) = H_imag[r][t][s];

        // Layer 1: FC + ReLU
        Eigen::VectorXf h1 = (W1_ * x + b1_).cwiseMax(0.0f);

        // Layer 2: FC + ReLU
        Eigen::VectorXf h2 = (W2_ * h1 + b2_).cwiseMax(0.0f);

        // Layer 3: FC + Tanh
        Eigen::VectorXf out = (W3_ * h2 + b3_).array().tanh();

        // Reshape output into delta_out[N_TX][N_SC]
        idx = 0;
        for (int t = 0; t < NTX; ++t)
            for (int s = 0; s < NSC; ++s)
                delta_out[t][s] = out(idx++);
    }

private:
    int n_rx_, n_tx_, n_sc_;
    int input_dim_, hidden_dim_, output_dim_;

    Eigen::MatrixXf W1_, W2_, W3_;
    Eigen::VectorXf b1_, b2_, b3_;

    bool load_matrix(const std::string& path, Eigen::MatrixXf& mat) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "[FCInference] Failed to open %s\n", path.c_str());
            return false;
        }
        size_t expected = mat.rows() * mat.cols() * sizeof(float);
        // Read row-major, then map into Eigen (column-major by default)
        std::vector<float> buf(mat.rows() * mat.cols());
        size_t read = fread(buf.data(), 1, expected, f);
        fclose(f);
        if (read != expected) {
            fprintf(stderr, "[FCInference] Size mismatch in %s: expected %zu, got %zu\n",
                    path.c_str(), expected, read);
            return false;
        }
        mat = Eigen::Map<Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(
            buf.data(), mat.rows(), mat.cols());
        printf("[FCInference] Loaded %s (%ld x %ld)\n", path.c_str(), mat.rows(), mat.cols());
        return true;
    }

    bool load_vector(const std::string& path, Eigen::VectorXf& vec) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "[FCInference] Failed to open %s\n", path.c_str());
            return false;
        }
        size_t expected = vec.size() * sizeof(float);
        size_t read = fread(vec.data(), 1, expected, f);
        fclose(f);
        if (read != expected) {
            fprintf(stderr, "[FCInference] Size mismatch in %s: expected %zu, got %zu\n",
                    path.c_str(), expected, read);
            return false;
        }
        printf("[FCInference] Loaded %s (%ld)\n", path.c_str(), vec.size());
        return true;
    }
};
