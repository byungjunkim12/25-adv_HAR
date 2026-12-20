%% Shared data for figure_RUAR_asr.m and figure_RUAR_link.m
acc_woNoise_real = 76.6;
ASR_GRAW_real = (acc_woNoise_real - [58.8, 56.0, 54.5, 44.8, 32.0, 30.0, 28.0, 16.0, 16.0]) / acc_woNoise_real * 100;
acc_woNoise   = 85.0;
ASR_GRAW      = (acc_woNoise - [84.7, 82.3, 73.7, 61.0, 55.0, 49.0, 34.7, 26.3, 23.0]) / acc_woNoise * 100;

nClass_RUAR   = 5;                      % RUAR activity classes  <<< CONFIRM
acc_random    = 100 / nClass_RUAR;
ASR_random_real = (acc_woNoise_real - acc_random) / acc_woNoise_real * 100;

% ---- payload compensation ON ----
BER_mux_on = [1e-5, 1e-5, 1.9e-5, 2.3e-5, 2.2e-4, 5.7e-4, 7.0e-4, 7.7e-4, 8.7e-4];
PER_mux_on = [1e-5, 1e-5, 0.0003, 0.0007, 0.0034, 0.0066, 0.0109, 0.037,  0.054];
BER_div_on = [1e-5, 1e-5, 1e-5,   3.4e-5, 5.8e-5, 4.3e-5, 4.7e-5, 7.5e-5, 1.4e-4];
PER_div_on = [1e-5, 1e-5, 1e-5,   1e-5,   0.003,  0.002,  0.001,  0.004,  0.009];

% ---- payload compensation OFF (LTF only) ----
BER_mux_off = [1e-5, 1e-5, 0.0002, 0.0003, 0.0005, 0.0058, 0.0068, 0.0797, 0.148];
PER_mux_off = [1e-5, 1e-5, 0.0005, 0.00136, 0.0034, 0.0066, 0.2767, 0.84, 0.9768];
BER_div_off = [1e-5, 1e-5, 1e-5, 2e-4, 5.5e-4, 1.5e-3, 1.8e-3, 2.5e-2, 4.4e-2];
PER_div_off = [1e-5, 1e-5, 1e-5, 1e-5, 3e-4, 5e-3, 5.57e-2, 4.27e-1, 7.08e-1];

PSR_mux_on  = 1 - PER_mux_on;   PSR_mux_off = 1 - PER_mux_off;
PSR_div_on  = 1 - PER_div_on;   PSR_div_off = 1 - PER_div_off;

xPos    = [-3.5, -2.0, -0.5, 1, 2, 3, 4, 5, 6];
xLabels = {'-20', '-15', '-10', '-5', '-4', '-3', '-2', '-1', '0'};
xLimNew = [-4.0, 6.5];

cON_bar  = [0.27 0.53 0.91];   cON_line  = [0.02 0.14 0.42];
cOFF_bar = [0.96 0.55 0.18];   cOFF_line = [0.58 0.16 0.01];

figure_save_path = './figure/';
