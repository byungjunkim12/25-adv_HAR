addpath('./utilities');

Nt = 1;
Nr = 4;
nSym = 10;
% nFFT = 64;

data_path = './../data/USRP_output';
% iq_filename = 'sim_pre_';
iq_filename = 'sim_pre_output_';
pkt_sync_filename = 'pkt_detect_';
% cfo_filename = 'CFO_my.f32';
LLTF_ch_filename = 'ltf_ch_';
% LSIG_bits_filename = 'lsig_bit.bin';

corr_coarCFO = false;
corr_fineCFO = false;

% cfg = wlanNonHTConfig;
cbw = 'CBW20';
fft_len = 64;
cp_len = 16;
d_threshold_width = 70;
pre_len_w_guard = 600;
idx_pil_to_data = [6, 20, 33, 47];

input_len = 40000;

[cfg, ind] = configWlan(cbw, 1, 800);
len_tx_pkt = 1400 + 600*Nt;

pfOffset = comm.PhaseFrequencyOffset('SampleRate', 20e6,...
    'FrequencyOffsetSource', 'Input port');
% figure;

% % %% Packet synchronization
% % %% GNU Radio-based packet synchronization
start_offset_GNU = zeros(1, Nr);
% % figure;
% for iRX = 1:Nr
%     pkt_oot = read_seq(fullfile(data_path, pkt_sync_filename + string(iRX) + '.bin'), 'uint8');
%     pkt_oot = pkt_oot(d_threshold_width + (2*cp_len-1):end);
%     % plot(pkt_oot(1:min(input_len, numel(pkt_oot)))); hold on;
%     [pkt_rem_oot, ~, rem_idx_oot] =...
%         unique(mod(find(pkt_oot == 1), len_tx_pkt));
%     [~, rem_counts_oot_idx] = max(accumarray(rem_idx_oot, 1));
%     start_offset_GNU(iRX) = double(pkt_rem_oot(rem_counts_oot_idx) - 1);
% end
start_offset_GNU(:) = 780;

start_offset_MAT = zeros(1, Nr);
for iRX = 1:Nr
    iq = read_complex_iq(fullfile(data_path, iq_filename + string(iRX) + '.iq'));
    if iRX == 1
        iq_mat = zeros(min(input_len, size(iq, 1)), Nr);
    end
    iq_mat(:, iRX) = iq(1:size(iq_mat, 1));

    %% Step 1: packet detection using STF
    %% MATLAB-based packet synchronization
    pkt_offset = pkt_detect(iq_mat(:, iRX), cfg, start_offset_GNU(iRX));
    % if numel(pkt_offset) == 0
    %     pkt_offset = 0;
    % end

    iq_pre = iq_mat((pkt_offset+ind.LSTF(1)):(pkt_offset+ind.LSIG(2)), iRX);
    if corr_coarCFO
        iq_STF = iq_pre(ind.LSTF(1):ind.LSTF(2));
        coar_CFO = wlanCoarseCFOEstimate(iq_STF, cbw);
        iq_mat(:, iRX) = pfOffset(iq_mat(:, iRX), -1*coar_CFO);
    end

    %% Step 2: packet synchronization using L-LTF
    iq_pre = iq_mat(...
        (pkt_offset+ind.LSTF(1)) : (pkt_offset+ind.LSIG(2)), iRX);
    start_offset_MAT(iRX) = ...
        wlanSymbolTimingEstimate(iq_pre, cbw) + pkt_offset ;
    start_offset_MAT(iRX) = double(mod(start_offset_MAT(iRX), len_tx_pkt));
end
start_offset_MAT(:) = 800;


% %% Cross-check: MATLAB vs GNU Radio Sync
% try
%     for iRX = 1:nRX
%         tol = 1;
%         d = abs(start_offset_MAT(iRX) - start_offset_GNU(iRX));
%         assert(d <= tol, ...
%             sprintf('Packet synchronization mismatch: Δ=%d (MAT=%d, GNU=%d)', ...
%             d, start_offset_MAT(iRX), start_offset_GNU(iRX)));
%         disp("RX " + string(iRX) + " packet synchronization SUCCESS! ✅");
%     end
% catch ME
%     warning('%s', 'Packet synchronization mismatch');            % show the message
%     figure;
%     for iRX = 1:nRX
%         plot(abs(iq_mat(1:min(10000, size(iq_mat, 1)), iRX))); hold on;
%     end
%     sgtitle('Packet synchronization mismatch');                  % put it on the figure too
% end

%% Step 3: Fine CFO correction
%% MATLAB-based fine CFO correction using L-LTF
% for iRX = 1:nRX
%     iq_LLTF = iq(...
%         (start_offset_MAT(iRX)+ind.LLTF(1)):(start_offset_MAT(iRX)+ind.LLTF(2)));
%     cfo_MAT = wlanFineCFOEstimate(iq_LLTF, cbw);
%     if corr_fineCFO
%         iq = pfOffset(iq, -1*cfo_MAT);
%     end
% end


%% Step 4: Channel estimation using L-LTF
%% MATLAB-based channel estimation using L-LTF
ch_est_LLTF_MAT = zeros(52, Nt, Nr);
noiseVarEst     = zeros(Nt, Nr);
% start_offset_GNU = [2555, 2199];
for iRX = 1:Nr
    iq = iq_mat(:, iRX);
    for iTX = 1:Nt
        iq_LLTF = iq(...
            (start_offset_MAT(iRX)+pre_len_w_guard*(iTX-1)+ind.LLTF(1)) :...
            (start_offset_MAT(iRX)+pre_len_w_guard*(iTX-1)+ind.LLTF(2)));
        demod_LLTF_MAT = wlanLLTFDemodulate(iq_LLTF, cfg);
        ch_est_LLTF_MAT(:, iTX, iRX) = wlanLLTFChannelEstimate(demod_LLTF_MAT, cfg);
    end
end

% %% GNU Radio-based channel estimation using L-LTF
% ch_est_LLTF_GNU = zeros(52, Nt, Nr);
% for iRX = 1:Nr
%     ch_est_LLTF_GNU_RX = read_complex_iq(fullfile(data_path, LLTF_ch_filename + string(iRX) + '.iq'));
%     for iTX = 1:Nt
%         ch_est_LLTF_GNU(:, iTX, iRX) = ch_est_LLTF_GNU_RX(1+(iTX-1)*size(demod_LLTF_MAT, 1) :...
%             iTX*size(demod_LLTF_MAT, 1));
% 
%         % Cross-check: MATLAB vs GNU Radio channel estimation
%         assert(norm(abs(ch_est_LLTF_MAT(:, iTX, iRX) - ch_est_LLTF_GNU(:, iTX, iRX)), "fro") /...
%             norm(ch_est_LLTF_MAT(:, iTX, iRX), "fro") < 0.001,...
%             'Channel estimation mismatch between MATLAB and GNU Radio.');
%         disp("TX " + string(iTX) + " RX " + string(iRX) + ": Channel estimation SUCCESS within <0.1%! ✅");
%     end
% end
% % ch_est_GNU = reshape(ch_est_GNU, size(demod_LTF_MAT, 1), []);
% ch_est_LLTF_GNU_woPil = permute(ch_est_LLTF_GNU(setdiff(1:52, idx_pil_to_data), :, :), [1, 3, 2]);
ch_est_LLTF_MAT_woPil = permute(ch_est_LLTF_MAT(setdiff(1:52, idx_pil_to_data), :, :), [1, 3, 2]);

%% Step 5: L-SIG recovery
%% MATLAB-based L-SIG recovery
[~, lsig_bits] = wlanLSIG(cfg);
for iRX = 1:Nr
    iq = iq_mat(:, iRX);
    for iTX = 1:Nt
        if_LSIG = iq(...
            start_offset_MAT(iRX)+pre_len_w_guard*(iTX-1)+ind.LSIG(1) :...
            start_offset_MAT(iRX)+pre_len_w_guard*(iTX-1)+ind.LSIG(2));
        rx_LSIG_data_MAT =...
            wlanLSIGRecover(if_LSIG, ch_est_LLTF_MAT(:, iTX, iRX), 0.1, cbw);
        
        % %% Cross-check: MATLAB-based transmitted LSIG bits 
        lsig_bit_acc_MAT = sum(rx_LSIG_data_MAT == lsig_bits) / numel(lsig_bits);
        
        assert(lsig_bit_acc_MAT == 1,...
            'L-SIG bits mismatch between MATLAB and Transmitted signals.');
        disp("TX " + string(iTX) + " RX " + string(iRX) + ": Ch. Est. verified with 100% L-SIG recovery accuracy! ✅");
    end
end

%% Step 6: MIMO detection evaluation
tic;
sym_idx_mat = zeros(numel(idx_data), Nt, nSym);
for iSym = 1:nSym
    iq_pay_sym = zeros(fft_len, Nr);
    for iRX = 1:Nr
        % iq_pay_sym(:, iRX) = iq_mat(...
        %     start_offset_MAT(iRX) + (iSym-1)*(fft_len+cp_len) + 600*(Nr)-200+cp_len+1 :...
        %     start_offset_MAT(iRX) + iSym*(fft_len+cp_len) + 600*(Nr)-200, iRX);

        iq_pay_sym(:, iRX) = iq_mat(...
            21817 + (iSym-1)*(fft_len+cp_len): 21880 + (iSym-1)*(fft_len+cp_len), iRX);

    end
    iq_pay_sym_freq = fftshift(fft(iq_pay_sym, fft_len, 1), 1);
    % if numel(size(iq_pay_sym_freq)) < 3
    %     temp_size = size(iq_pay_sym_freq);
    %     iq_pay_sym_freq = reshape(iq_pay_sym_freq, [temp_size(1), 1, temp_size(2:end)]);
    % end
    [sym_est, sym_idx] = mimo_ml(iq_pay_sym_freq(idx_data, :), ch_est_LLTF_MAT_woPil);
    sym_idx = sym_idx - 1;
    sym_idx_mat(:, :, iSym) = sym_idx;
end
toc;

bit_acc_ML_MAT = sum(sym_idx_mat == dataBits, 'all') / numel(dataBits);
disp("ML detection accuracy (MATLAB): " + string(100*bit_acc_ML_MAT) + "%");


tic;
sym_idx_mat = zeros(numel(idx_data), Nt, nSym);
for iSym = 1:nSym
    iq_pay_sym = zeros(fft_len, Nr);
    for iRX = 1:Nr
        % iq_pay_sym(:, iRX) = iq_mat(...
        %     start_offset_MAT(iRX) + (iSym-1)*(fft_len+cp_len) + 600*(Nr)-200+cp_len+1 :...
        %     start_offset_MAT(iRX) + iSym*(fft_len+cp_len) + 600*(Nr)-200, iRX);

        iq_pay_sym(:, iRX) = iq_mat(...
            21817 + (iSym-1)*(fft_len+cp_len): 21880 + (iSym-1)*(fft_len+cp_len), iRX);

    end
    iq_pay_sym_freq = fftshift(fft(iq_pay_sym, fft_len, 1), 1);
    % if numel(size(iq_pay_sym_freq)) < 3
    %     temp_size = size(iq_pay_sym_freq);
    %     iq_pay_sym_freq = reshape(iq_pay_sym_freq, [temp_size(1), 1, temp_size(2:end)]);
    % end
    [sym_est, sym_idx] = mimo_zf(iq_pay_sym_freq(idx_data, :), ch_est_LLTF_MAT_woPil);
    sym_idx = sym_idx - 1;
    sym_idx_mat(:, :, iSym) = sym_idx;
end
toc;

bit_acc_ZF_MAT = sum(sym_idx_mat == dataBits, 'all') / numel(dataBits);
disp("ZF detection accuracy (MATLAB): " + string(100*bit_acc_ZF_MAT) + "%");

data_bin = read_seq(fullfile(data_path, 'data_dec.bin'), 'uint8');
data_bin_res = reshape(data_bin', Nt, [])';
data_bin_res_sym = zeros(48, 2, 10);
for iSym = 1 : nSym
    data_bin_res_sym(:, :, iSym) = data_bin_res((iSym-1)*48+1:iSym*48, :);
end
data_bin_res_sym = flip(data_bin_res_sym, 2);
bit_acc_GNU = sum(dataBits == data_bin_res_sym, 'all')/ numel(data_bin_res_sym);

disp("ML detection accuracy (GNURadio): " + string(100*bit_acc_GNU) + "%");