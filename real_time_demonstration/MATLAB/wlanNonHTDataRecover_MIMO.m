function [bits_dec, bits_enc, csiData] = wlanNonHTDataRecover_MIMO( ...
    rx, chanEst, noiseVarEst, demodAlg, cfgNonHT)
switch cfgNonHT.MCS
    case 0
        modOrder = 1;
    case 2
        modOrder = 2;
    case 4
        modOrder = 4;
end

nRX = size(chanEst, 2);
nTX = size(chanEst, 3);

ofdmInfo = wlan.internal.vhtOFDMInfo('NonHT-Data', cfgNonHT.ChannelBandwidth);
OFDMSymbolOffset = 0.75;

numSym = ceil(size(rx, 1) / (ofdmInfo.FFTLength + ofdmInfo.CPLength));
rx_reshape = reshape(rx, [ofdmInfo.FFTLength + ofdmInfo.CPLength, numSym, size(rx, 2)]);

start_sym_index = single(ofdmInfo.CPLength * OFDMSymbolOffset);
rx_reshape_CP_removal = rx_reshape([ofdmInfo.CPLength + 1 ...
    : start_sym_index + ofdmInfo.FFTLength, start_sym_index + 1 : ofdmInfo.CPLength], :, :);

demod_ = fftshift(fft(rx_reshape_CP_removal, [], 1), 1);
demod = demod_(ofdmInfo.ActiveFFTIndices, :, :) * sqrt(ofdmInfo.NumTones) / ofdmInfo.FFTLength;

% TODO: Pilot tracking (MIMO, PreEQ)

ofdmDataOutOne20MHz = demod(ofdmInfo.DataIndices,:,:);
chanEstDataOne20MHz = chanEst(ofdmInfo.DataIndices, :, :);

nss = size(ofdmDataOutOne20MHz, 3);
[eqDataSym_ss, csiData_ss] = wlan.internal.wlanEqualize(ofdmDataOutOne20MHz,...
    chanEstDataOne20MHz, 'MMSE', noiseVarEst);

% eqDataSym = zeros([size(ofdmDataOutOne20MHz), nTX]);
csiData = zeros(size(chanEstDataOne20MHz));
for iRX = 1 : nRX
    for iTX = 1 : nTX
        [eqDataSym_ss, csiData_ss] = wlan.internal.wlanEqualize(ofdmDataOutOne20MHz(:, :, iRX),...
            chanEstDataOne20MHz(:, iRX, iTX), 'MMSE', 0.1);
        eqDataSym(:, :, iRX, iTX) = eqDataSym_ss;
        csiData(:, iRX, iTX) = csiData_ss;
    end
end

if demodAlg == "ML"
    bitsML = mimoMLDecodePerToneML(ofdmDataOutOne20MHz, chanEstDataOne20MHz, modOrder);
elseif demodAlg == "PARAMAX"
    bitsML = mimoMLDecodePerToneParamax(ofdmDataOutOne20MHz, chanEstDataOne20MHz, modOrder);
else
    error("Unknown demodAlg");
end

if modOrder == 1
    bits_enc = (1 - bitsML);
else
    bits_enc = bitsML;
end

mcsTable = wlan.internal.getRateTable(cfgNonHT);
for iTX = 1 : nTX
    deintlvrOut = wlanBCCDeinterleave(single(bitsML(:, iTX)), 'Non-HT', mcsTable.NCBPS);

    % Channel decoding
    if modOrder == 1
        decBits = wlanBCCDecode((2*deintlvrOut - 1), mcsTable.Rate);
    else
        decBits = wlanBCCDecode((1 - 2*deintlvrOut), mcsTable.Rate);
    end

    % Derive initial state of the scrambler
    scramSeqInit = decBits(1:7);
    scramInitBits = wlan.internal.scramblerInitialState(scramSeqInit);

    % Remove pad and tail bits, and descramble
    if all(scramInitBits==0)
        % Scrambler initialization invalid (0), therefore do not descramble
        descramDataOut = decBits(1:(16+8*cfgNonHT.PSDULength));
    else
        descramDataOut = wlanScramble(decBits(1:(16+8*cfgNonHT.PSDULength)), scramInitBits);
    end

    % Remove the 16 service bits
    psdu = descramDataOut(17:end);
    if iTX == 1
        bits_dec = zeros(size(psdu, 1), nTX);
    end
    bits_dec(:, iTX) = psdu;
end

% bitsML_ref = mimoMLDecodePerToneML(ofdmDataOutOne20MHz, chanEstDataOne20MHz, modOrder);
% bitsML_pmx = mimoMLDecodePerToneParamax(ofdmDataOutOne20MHz, chanEstDataOne20MHz, modOrder); 

% fprintf("coded-bit mismatch rate: TX1=%.3f%% TX2=%.3f%%\n", ...
%     100*mean(bitsML_ref(:,1)~=bitsML_pmx(:,1)), ...
%     100*mean(bitsML_ref(:,2)~=bitsML_pmx(:,2)));

end

function bitsML = mimoMLDecodePerToneML(Ydata, Hdata, modOrder)
    [Nsc, Nsym, Nr] = size(Ydata);
    Nt = size(Hdata, 3);

    % modOrder = bits per symbol: 1(BPSK), 2(QPSK), 4(16QAM)
    switch modOrder
        case 1  % BPSK
            Msym = 2; bits_per_sym = 1;
            constel = complex([+1; -1], 0);      % symIdx 0..1
            bitsTab = int8([0; 1]);              % 0->0, 1->1

        case 2  % QPSK Gray (matches your C++ mapping style)
            Msym = 4; bits_per_sym = 2;
            s = 1/sqrt(2);

            % symIdx: 0,1,2,3  (Gray)
            % 0: (-s,-s) -> 00
            % 1: (-s,+s) -> 01
            % 2: (+s,+s) -> 11
            % 3: (+s,-s) -> 10
            constel = [complex(-s,-s); complex(-s,+s); complex(+s,+s); complex(+s,-s)];
            bitsTab = int8([0 0; 0 1; 1 1; 1 0]);

        case 4  % 16QAM Gray (I and Q each 4-PAM Gray)
            Msym = 16; bits_per_sym = 4;

            % 4-PAM Gray levels: bits -> level
            % 00 -> -3
            % 01 -> -1
            % 11 -> +1
            % 10 -> +3
            levels = [-3 -1 +1 +3];  % index 0..3 in Gray order above
            bits2  = int8([0 0; 0 1; 1 1; 1 0]); % same Gray order for 2-bit PAM

            % Normalize average symbol energy to 1:
            % For 16QAM with levels ±1,±3, average Es = 10 per dimension? (total 10)
            % So scale by 1/sqrt(10)
            a = 1/sqrt(10);

            constel = complex(zeros(Msym,1));
            bitsTab = int8(zeros(Msym,4));

            idx = 1;
            for iI = 1:4
                for iQ = 1:4
                    I = levels(iI);
                    Q = levels(iQ);
                    constel(idx) = a * complex(I, Q);

                    % Bits: [bI1 bI0 bQ1 bQ0] (I bits first, then Q bits)
                    bitsTab(idx,:) = [bits2(iI,:) bits2(iQ,:)];
                    idx = idx + 1;
                end
            end

        otherwise
            error('modOrder must be 1(BPSK), 2(QPSK), or 4(16QAM).');
    end

    Mcand = Msym^Nt;

    % stride: C++-equivalent (t=0..Nt-1, stride[0]=1)
    stride = ones(1, Nt);
    for t = 2:Nt
        stride(t) = stride(t-1) * Msym;
    end

    % Candidate symbol vectors Xcand: [Nt x Mcand]
    Xcand = complex(zeros(Nt, Mcand));
    symIdxCand = zeros(Nt, Mcand); % 0..Msym-1
    for m = 0:(Mcand-1)
        for t = 1:Nt
            sym_idx = floor(m / stride(t)) - Msym * floor(floor(m / stride(t))/Msym);
            symIdxCand(t, m+1) = sym_idx;
            Xcand(t, m+1) = constel(sym_idx+1);
        end
    end

    % Output bits per TX
    NbitsPerTx = Nsc * Nsym * bits_per_sym;
    bitsML = zeros(NbitsPerTx, Nt, 'int8');
    w = ones(1, Nt);

    for n = 1:Nsym
        for k = 1:Nsc
            y = squeeze(Ydata(k, n, :));   % [Nr x 1]
            H = squeeze(Hdata(k, :, :));   % [Nr x Nt]

            best_m = 1;
            best_err = inf;

            for m = 1:Mcand
                x = Xcand(:, m);                 % [Nt x 1]
                err = sum(abs(y - H*x).^2);      % scalar
                if err < best_err
                    best_err = err;
                    best_m = m;
                end
            end

            % Map candidate -> bits for each TX
            for t = 1:Nt
                si = symIdxCand(t, best_m) + 1;  % 1..Msym
                if bits_per_sym == 1
                    bitsML(w(t), t) = bitsTab(si);
                    w(t) = w(t) + 1;
                else
                    bitsML(w(t):w(t)+bits_per_sym-1, t) = bitsTab(si, :).';
                    w(t) = w(t) + bits_per_sym;
                end
            end
        end
    end
end




function bitsPMX = mimoMLDecodePerToneParamax(Ydata, Hdata, modOrder)
% Paper-style ParaMax:
% 1) build Ising problem matrix from H and H^H y
% 2) run 2-replica PT + Metropolis using incremental cdspls updates
% 3) map best spin state -> symbol index -> bits

    [Nsc, Nsym, Nr] = size(Ydata);
    Nt = size(Hdata, 3);

    assert(modOrder==1 || modOrder==2, "Supports BPSK/QPSK only for now.");
    % assert(Nt==2, "Start with Nt=2 for validation (extend later).");

    % spins per TX
    if modOrder==1
        Q = 1; Msym = 2; bps = 1;
        constel = complex([+1; -1], 0); % sym_idx 0..1
        bitsTab = int8([0; 1]);
    else
        Q = 2; Msym = 4; bps = 2;
        s = 1/sqrt(2);
        constel = [complex(-s,-s); complex(-s,+s); complex(+s,+s); complex(+s,-s)];
        bitsTab = int8([0 0; 0 1; 1 1; 1 0]);
    end

    n_vars = Nt * Q;   % BPSK:2, QPSK:4

    % output bits
    NbitsPerTx = Nsc * Nsym * bps;
    bitsPMX = zeros(NbitsPerTx, Nt, 'int8');
    w = ones(1, Nt);

    % ---- ParaMax knobs (paper-style) ----
    num_sweeps   = 10;
    num_reads    = 4;       % multiple independent runs (PEs analogue)
    use_pt       = true;     % paper uses PT
    temps        = [0.05, 0.1];   % 2 replicas (paper-style)
    % temps        = [0.05, 0.15]; % try if needed

    % Run per tone/symbol
    for n = 1:Nsym
        for k = 1:Nsc
            y = squeeze(Ydata(k,n,:));    % [Nr x 1]
            H = squeeze(Hdata(k,:,:));    % [Nr x Nt]

            % Build Ising problem_matrix (n_vars x n_vars)
            proj = (H') * y;  % Nt x 1 complex
            problem_matrix = zeros(n_vars, n_vars);
            [problem_matrix, jmax] = ising_generator_with_HY_sep_matlab(Nt, Q, H, proj, false, problem_matrix, 0);

            % Extract couplings/local fields like C++ (diagonal=local, offdiag=couplings)
            local_fields = diag(problem_matrix);
            couplings = problem_matrix;
            couplings(1:n_vars+1:end) = 0;  % zero diagonal

            % Run ParaMax-Ising solver to get best spin state
            best_state = paramax_metropolis_solver_matlab( ...
                couplings, local_fields, num_sweeps, num_reads, temps, use_pt);

            % Map best_state -> symbol indices (per TX)
            sym_idx = spins_to_symidx(best_state, modOrder);

            % Write bits for each TX (same as ML mapping)
            for t = 1:Nt
                si = sym_idx(t) + 1; % 1..Msym
                if bps == 1
                    bitsPMX(w(t), t) = bitsTab(si);
                    w(t) = w(t) + 1;
                else
                    bitsPMX(w(t):w(t)+bps-1, t) = bitsTab(si, :).';
                    w(t) = w(t) + bps;
                end
            end
        end
    end
end



function [problem_matrix, jmax] = ising_generator_with_HY_sep_matlab(n_t, Q, H, proj_all, is_recorded, problem_matrix, temp_max)
% H: [Nr x Nt] complex
% proj_all: [Nt x 1] complex = H^H y
% problem_matrix: [n_vars x n_vars] real (double)
% Returns jmax normalization

    Nt = n_t;

    if ~is_recorded
        if Q == 1
            % ----- BPSK -----
            % d_H_inner = 2*H^H H
            dHin = 2 * (H' * H);  % Nt x Nt complex

            for i = 1:Nt
                for k = 1:(i-1)
                    v = real(dHin(k,i));
                    problem_matrix(k,i) = v;
                    problem_matrix(i,k) = v;
                end
            end

            for i = 1:Nt
                problem_matrix(i,i) = -2 * real(proj_all(i));
            end

            jmax = max(abs(problem_matrix(:)));
            if jmax < 1e-12, jmax = 1; end
            problem_matrix(:) = problem_matrix(:) / jmax;
            return;
        end

        if Q == 2
            % ----- QPSK -----
            dHin = 2 * (H' * H); % Nt x Nt complex

            for i = 1:Nt
                for k = 1:(i-1)
                    proj = dHin(k,i);
                    v00 = real(proj);
                    v01 = imag(proj);
                    v10 = -imag(proj);
                    v11 = real(proj);

                    % 2*k-1 is Re(k), 2*k is Im(k) in MATLAB 1-index
                    rk = 2*k-1; ik = 2*k;
                    ri = 2*i-1; ii = 2*i;

                    problem_matrix(rk, ri) = v00; problem_matrix(ri, rk) = v00;
                    problem_matrix(ik, ri) = v01; problem_matrix(ri, ik) = v01;
                    problem_matrix(rk, ii) = v10; problem_matrix(ii, rk) = v10;
                    problem_matrix(ik, ii) = v11; problem_matrix(ii, ik) = v11;
                end
            end

            % local fields on diagonal: -2*proj
            for i = 1:Nt
                base = 2*i-1;
                problem_matrix(base, base)     = -2 * real(proj_all(i));
                problem_matrix(base+1, base+1) = -2 * imag(proj_all(i));
            end

            jmax = max(abs(problem_matrix(:)));
            if jmax < 1e-12, jmax = 1; end
            problem_matrix(:) = problem_matrix(:) / jmax;
            return;
        end

        error("Q must be 1(BPSK) or 2(QPSK)");
    else
        % recorded mode (rare)
        if temp_max == 0, temp_max = 1; end
        t_proj = -2 * proj_all / temp_max;

        if Q == 1
            for i=1:Nt
                problem_matrix(i,i) = real(t_proj(i));
            end
            jmax = temp_max; return;
        end

        if Q == 2
            for i=1:Nt
                base = 2*i-1;
                problem_matrix(base, base)     = real(t_proj(i));
                problem_matrix(base+1, base+1) = imag(t_proj(i));
            end
            jmax = temp_max; return;
        end

        error("Q must be 1/2");
    end
end



function best_state = paramax_metropolis_solver_matlab(couplings, local_fields, num_sweeps, num_reads, temps, use_pt)
% couplings: [n_vars x n_vars] real, diagonal must be 0
% local_fields: [n_vars x 1] real
% temps: [1 x num_replicas], num_replicas = 2 for paper-style
% Returns best spin state (n_vars x 1), spins in {-1,+1}
    n_vars = length(local_fields);
    num_replicas = numel(temps);

    betas = 1 ./ temps(:);  % column
    % state storage: states_copy is [n_vars x (num_reads*num_replicas)]
    total_cols = num_reads * num_replicas;

    % init random states: ±1
    states_copy = 2*(rand(n_vars, total_cols) > 0.5) - 1;

    % cdss_all = states^T * couplings  (but we want [n_vars x total_cols])
    % in C++ they had: cdss_all = pysa_states * couplings then transpose
    % Here: for each col c, cdss(:,c) = couplings * s(:,c)  (or s^T*couplings transpose)
    % We need cdspls update like: cdspls(:,k) += 2*s_i * couplings(:,pos)
    % That matches cdspls = couplings * s  (column form).
    cdss_all = couplings * states_copy;

    % energy_cp_list = 0.5 * sum( s .* (couplings*s) )
    energy_cp_list = 0.5 * sum(states_copy .* cdss_all, 1).';  % [total_cols x 1]

    % total energies include local field term: s^T * local_fields
    total_energies = energy_cp_list + (states_copy.' * local_fields);

    best_E = inf;
    best_state = states_copy(:,1);

    blk = 1 + num_replicas * n_vars;              % per sweep randomness
    raw_len = num_reads * num_sweeps * blk;
    raw_log = log(max(rand(raw_len,1), 1e-12));   % log(U)

    raw_idx = 1;

    for i = 1:num_reads
        base = (i-1)*num_replicas;

        % cdspls(:,r) = cdss_all(:, base+r) + local_fields
        cdspls = zeros(n_vars, num_replicas);
        for r = 1:num_replicas
            cdspls(:,r) = cdss_all(:, base+r) + local_fields;
        end

        exchanged = false;

        for s = 1:num_sweeps
            log_r_pt = raw_log(raw_idx); raw_idx = raw_idx + 1;

            % For each replica
            for r = 1:num_replicas
                % pick which beta-scaled log table to use (paper has 2 replicas)
                % Here we compute accept using standard Metropolis with log(U) and ΔE/T.
                % We'll implement: accept if log(U) < -ΔE/T
                % Since we have delta_half_energy structure, easiest is compute ΔE exactly (see below).

                col = base + r;     % column index in states_copy / total_energies

                for pos = 1:n_vars
                    s_i = states_copy(pos, col);

                    % In C++: delta_half_energy = s_i * cdspls(pos,r)
                    % and update E -= 2*delta_half_energy when flip.
                    delta_half = s_i * cdspls(pos, r);
                    dE = - 2 * delta_half;   % energy change if we flip (sign convention consistent with their update)

                    % Metropolis accept: accept if dE <= 0 or log(U) < -dE * beta
                    logu = raw_log(raw_idx); raw_idx = raw_idx + 1;

                    if (dE <= 0) || (logu < -dE * betas(r))
                        % flip
                        states_copy(pos, col) = -states_copy(pos, col);

                        % update cdspls(:,r) += 2 * s_new * couplings(:,pos)
                        % note s_new = states_copy(pos,col)
                        cdspls(:, r) = cdspls(:, r) + 2 * states_copy(pos, col) * couplings(:, pos);

                        % update cdss_all(:,col) similarly so energy_cp_list remains consistent if needed
                        cdss_all(:, col) = cdss_all(:, col) + 2 * states_copy(pos, col) * couplings(:, pos);

                        % update total energy
                        total_energies(col) = total_energies(col) + dE;
                    end
                end

                if total_energies(col) < best_E
                    best_E = total_energies(col);
                    best_state = states_copy(:, col);
                end
            end

            % PT swap between adjacent replicas (paper uses 2 replicas)
            if use_pt && num_replicas == 2
                col1 = base + 1;
                col2 = base + 2;
                d = (betas(1) - betas(2)) * (total_energies(col2) - total_energies(col1));
                % accept swap if log(U) < d  (standard PT)
                if (d >= 0) || (log_r_pt < d)
                    % swap betas (or swap states; either works if consistent)
                    % betas([1 2]) = betas([2 1]);

                    % swap cdspls columns (since cdspls depends on local state)
                    tmp = cdspls(:,1); cdspls(:,1)=cdspls(:,2); cdspls(:,2)=tmp;

                    % swap states_copy columns
                    tmp = states_copy(:,col1); states_copy(:,col1)=states_copy(:,col2); states_copy(:,col2)=tmp;

                    % swap cdss_all columns
                    tmp = cdss_all(:,col1); cdss_all(:,col1)=cdss_all(:,col2); cdss_all(:,col2)=tmp;

                    % swap energies
                    tmpE = total_energies(col1); total_energies(col1)=total_energies(col2); total_energies(col2)=tmpE;

                    exchanged = ~exchanged; %#ok<NASGU>
                end
            end
        end
    end
end



function sym_idx = spins_to_symidx(best_state, modOrder)
% Returns sym_idx per TX in 0..Msym-1 (not 1-indexed)

    if modOrder == 1
        % BPSK: spin +1 => +1 => sym_idx=0, spin -1 => -1 => sym_idx=1
        Nt = numel(best_state);
        sym_idx = zeros(Nt,1);
        for t=1:Nt
            sym_idx(t) = (best_state(t) < 0); % true->1, false->0
        end
        return;
    end

    % QPSK: best_state = [Re0,Im0, Re1,Im1,...] spins ±1
    Nt = numel(best_state)/2;
    sym_idx = zeros(Nt,1);
    for t=1:Nt
        re = best_state(2*t-1);
        im = best_state(2*t);
        % mapping to your order: 0(-,-),1(-,+),2(+,+),3(+,-)
        if re < 0 && im < 0, sym_idx(t)=0;
        elseif re < 0 && im > 0, sym_idx(t)=1;
        elseif re > 0 && im > 0, sym_idx(t)=2;
        else, sym_idx(t)=3;
        end
    end
end