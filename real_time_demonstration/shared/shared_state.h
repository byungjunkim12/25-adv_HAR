#pragma once
#include <cstdint>
#include <pthread.h>

// Dimensions
static constexpr int N_RX  = 2;
static constexpr int N_TX  = 2;
static constexpr int N_SC  = 52;  // active subcarriers

struct SharedState {
    // -------------------------------------------------------
    // H matrix: [nRX][nTX][nSC] complex float
    // Written by GNURadio RX, read by Transmitter
    // -------------------------------------------------------
    float H_real[N_RX][N_TX][N_SC];
    float H_imag[N_RX][N_TX][N_SC];

    // -------------------------------------------------------
    // δ frequency domain: [nTX][nSC], real only (+1/-1)
    // Written by Transmitter (after RL inference), used for perturbed TX
    // -------------------------------------------------------
    float delta_freq[N_TX][N_SC];

    // -------------------------------------------------------
    // State flags
    // -------------------------------------------------------
    uint64_t frame_id;   // TX frame counter (odd=unperturbed, even=perturbed)
    bool H_ready;        // RX wrote a new H
    bool delta_ready;    // delta has been computed for current frame

    // -------------------------------------------------------
    // Mutex for atomic access
    // -------------------------------------------------------
    pthread_mutex_t mutex;
    pthread_mutexattr_t mutex_attr;
};

// Shared memory name and size
static constexpr const char* SHM_NAME = "/paramax_shared_state";
static constexpr size_t SHM_SIZE = sizeof(SharedState);
