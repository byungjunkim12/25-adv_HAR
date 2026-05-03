function [xhat_sym, xhat_idx] = mimo_zf(iq_payload_sym, H, constellation)
% ZF (또는 Tikhonov/MMSE) detector for Nt=1..4; single OFDM payload symbol over Nsc tones.
%
% Inputs
%   iq_payload_sym : [Nsc x Nr]  (톤별 수신 심볼)
%   H              : one of
%                    [Nr x Nt], [Nsc x Nr x Nt], [Nr x Nt x Nsc],
%                    [Nsc x Nr] (Nt=1 squeeze), [Nr x Nsc] (Nt=1 squeeze)
%   constellation  : 1xM (기본 BPSK = [-1 +1])
%   lambda         : >=0 regularization (기본 0 → 순수 ZF, >0 → MMSE/Tikhonov)
%
% Outputs
%   xhat_sym  : [Nsc x Nt]  (톤별 검출된 송신 심볼, 하드 디시전)
%   xhat_idx  : [Nsc x Nt]  (성좌점 인덱스 1..M)

    if nargin < 3 || isempty(constellation)
        constellation = [-1, +1];
    end
    if nargin < 4 || isempty(lambda)
        lambda = 0;
    end
    symset = constellation(:).';      % 1 x M
    M = numel(symset);

    [Nsc, Nr] = size(iq_payload_sym);

    % --- Nt 추정 및 H 슬라이싱 방식 결정 (ML 코드와 동일)
    [Nt, form] = infer_Nt_and_form(H, Nsc, Nr);
    assert(Nt >= 1 && Nt <= 16, 'This ZF helper recommends Nt in [1..16] (got %d).', Nt);

    xhat_sym = complex(zeros(Nsc, Nt));
    xhat_idx = zeros(Nsc, Nt);

    for k = 1:Nsc
        yk = iq_payload_sym(k, :).';            % [Nr x 1]
        Hk = pick_Hk(H, k, Nsc, form, Nr, Nt);  % [Nr x Nt]

        % --- ZF or MMSE equalization
        if lambda > 0
            % Tikhonov/MMSE: (H^H H + lambda I)^{-1} H^H y
            A = (Hk' * Hk + lambda * eye(Nt));
            x_ls = A \ (Hk' * yk);
        else
            % ZF: robust pseudo-inverse
            % (wide/underdetermined인 경우에도 최소-노름 해 반환)
            x_ls = pinv(Hk) * yk;
            % 대안: Nr>=Nt & rank(Hk)=Nt일 때는 (H^H H)\(H^H yk)이 더 빠름
            % if Nr >= Nt && rank(Hk) >= Nt
            %     x_ls = (Hk' * Hk) \ (Hk' * yk);
            % end
        end

        % --- 하드 디시전 (성좌점에서 최근접점)
        for t = 1:Nt
            [~, idx] = min(abs(x_ls(t) - symset));
            xhat_sym(k, t) = symset(idx);
            xhat_idx(k, t) = idx;
        end
    end
end

function [Nt, form] = infer_Nt_and_form(H, Nsc, Nr)
% Nt를 추정하고, 톤별 H 슬라이싱 표기(form) 리턴
    sz = size(H);
    switch numel(sz)
    case 2
        if     sz(1) == Nsc && sz(2) == Nr
            % [Nsc x Nr]  (Nt=1 squeeze; H(k,:).')
            Nt = 1; form = "NscxNr";
        elseif sz(1) == Nr  && sz(2) == Nsc
            % [Nr x Nsc]  (Nt=1 squeeze; H(:,k))
            Nt = 1; form = "NrxNsc";
        elseif sz(1) == Nr
            % [Nr x Nt] flat
            Nt = sz(2); form = "NrxNt_flat";
        else
            error('Unsupported H size (2D): [%d x %d]', sz(1), sz(2));
        end

    case 3
        if     sz(1) == Nsc
            % [Nsc x Nr x Nt]
            Nt = sz(3); form = "NscxNrxNt";
        elseif sz(3) == Nsc
            % [Nr x Nt x Nsc]
            Nt = sz(2); form = "NrxNtxNsc";
        else
            error('Unsupported H size (3D): [%d x %d x %d]', sz(1), sz(2), sz(3));
        end

    otherwise
        error('Unsupported H ndims: %d', numel(sz));
    end
end

function Hk = pick_Hk(H, k, Nsc, form, Nr, Nt)
% Return [Nr x Nt] for subcarrier k according to 'form'.
    switch form
    case "NscxNr"       % [Nsc x Nr], Nt=1
        Hk = H(k, :).';                       % [Nr x 1]
    case "NrxNsc"       % [Nr x Nsc], Nt=1
        Hk = H(:, k);                         % [Nr x 1]
    case "NrxNt_flat"   % [Nr x Nt]
        Hk = H;                               % [Nr x Nt]
    case "NscxNrxNt"    % [Nsc x Nr x Nt]
        Hk = squeeze(H(k, :, :));             % [Nr x Nt]
    case "NrxNtxNsc"    % [Nr x Nt x Nsc]
        Hk = H(:, :, k);                      % [Nr x Nt]
    otherwise
        error('Unknown form: %s', form);
    end

    % 모양 통일 (특히 Nt=1)
    if isvector(Hk)
        Hk = reshape(Hk, [Nr, Nt]);
    end
end