function [xhat_sym, xhat_idx] = mimo_ml(iq_payload_sym, H, constellation)
% ML detector for Nt = 1..4 (and beyond), single OFDM payload symbol across Nsc subcarriers.
%
% Inputs
%   iq_payload_sym : [Nsc x Nr] complex  (수신 심볼, 톤별로 행)
%   H              : one of
%                    [Nr x Nt], [Nsc x Nr x Nt], [Nr x Nt x Nsc],
%                    [Nsc x Nr] (Nt=1 squeeze), [Nr x Nsc] (Nt=1 squeeze)
%   constellation  : 1xM 행 벡터 (기본 BPSK = [-1 +1])
%
% Outputs
%   xhat_sym  : [Nsc x Nt]  (톤별 검출된 송신 심볼)
%   xhat_idx  : [Nsc x Nt]  (심볼 인덱스 1..M)

    if nargin < 3 || isempty(constellation)
        constellation = [-1, +1];
    end
    symset = constellation(:).';   % 1 x M
    M = numel(symset);

    [Nsc, Nr] = size(iq_payload_sym);

    % --- Nt 추정 및 H 슬라이싱 방식 결정
    [Nt, form] = infer_Nt_and_form(H, Nsc, Nr);
    assert(Nt >= 1 && Nt <= 16, 'This ML helper recommends Nt in [1..16] (got %d).', Nt);

    % --- 후보 송신 벡터 Xcand: [Nt x Mcand]
    % Nt 차원 ndgrid 로 모든 조합 생성 (복소 성좌점 인덱스 조합을 만든 뒤 심볼 치환)
    idxCells = cell(1, Nt);
    if Nt == 1
        idxMat = 1:M;                 % 1 x M
    else
        [idxCells{:}] = ndgrid(1:M);
        idxMat = zeros(Nt, numel(idxCells{1}));
        for t = 1:Nt
            idxMat(t, :) = idxCells{t}(:).';
        end
    end
    Xcand = symset(idxMat);           % [Nt x (M^Nt)]
    Mcand = size(Xcand, 2);

    % cost 폭증 경고 (선택)
    if Mcand > 1e6
        warning('ML candidate count = %g (M^Nt). This may be very slow.', Mcand);
    end

    xhat_sym = complex(zeros(Nsc, Nt));
    xhat_idx = zeros(Nsc, Nt);

    for k = 1:Nsc
        yk = iq_payload_sym(k, :).';               % [Nr x 1]
        Hk = pick_Hk(H, k, Nsc, form, Nr, Nt);     % [Nr x Nt]

        % 모든 후보에 대해 || y - H*x ||^2
        HX   = Hk * Xcand;                         % [Nr x Mcand]
        diff = yk - HX;                            % [Nr x Mcand]
        errs = sum(abs(diff).^2, 1);               % 1 x Mcand

        [~, imin] = min(errs);
        xbest = Xcand(:, imin);                    % [Nt x 1]
        xhat_sym(k, :) = xbest.';                  % 1 x Nt

        % 각 스트림별 (Tx별) 심볼 인덱스
        for t = 1:Nt
            [~, idx_near] = min(abs(xbest(t) - symset));
            xhat_idx(k, t) = idx_near;             % 1..M
        end
    end
end

function [Nt, form] = infer_Nt_and_form(H, Nsc, Nr)
% Nt를 추정하고, 톤별 H를 어떻게 꺼낼지 표기(form) 리턴
    sz = size(H);
    switch numel(sz)
    case 2
        if     sz(1) == Nsc && sz(2) == Nr
            % H: [Nsc x Nr]  (Nt=1 squeeze; H(k,:).')
            Nt = 1; form = "NscxNr";
        elseif sz(1) == Nr  && sz(2) == Nsc
            % H: [Nr x Nsc]  (Nt=1 squeeze; H(:,k))
            Nt = 1; form = "NrxNsc";
        elseif sz(1) == Nr
            % H: [Nr x Nt] flat
            Nt = sz(2); form = "NrxNt_flat";
        else
            error('Unsupported H size (2D): [%d x %d]', sz(1), sz(2));
        end

    case 3
        if     sz(1) == Nsc
            % H: [Nsc x Nr x Nt]
            Nt = sz(3); form = "NscxNrxNt";
        elseif sz(3) == Nsc
            % H: [Nr x Nt x Nsc]
            Nt = sz(2); form = "NrxNtxNsc";
        else
            error('Unsupported H size (3D): [%d x %d x %d]', sz(1), sz(2), sz(3));
        end

    otherwise
        error('Unsupported H ndims: %d', numel(sz));
    end

    % 빠른 sanity
    if Nt < 1
        error('Inferred Nt < 1 from H.');
    end
end

function Hk = pick_Hk(H, k, Nsc, form, Nr, Nt)
% Return [Nr x Nt] for subcarrier k according to 'form'.
    switch form
    case "NscxNr"       % [Nsc x Nr], Nt=1
        Hk = H(k, :).';                         % [Nr x 1]
    case "NrxNsc"       % [Nr x Nsc], Nt=1
        Hk = H(:, k);                           % [Nr x 1]
    case "NrxNt_flat"   % [Nr x Nt], flat
        Hk = H;                                  % [Nr x Nt]
    case "NscxNrxNt"    % [Nsc x Nr x Nt]
        Hk = squeeze(H(k, :, :));                % [Nr x Nt]
    case "NrxNtxNsc"    % [Nr x Nt x Nsc]
        Hk = H(:, :, k);                         % [Nr x Nt]
    otherwise
        error('Unknown form: %s', form);
    end

    % 모양 강제 통일 (특히 Nt=1일 때)
    if isvector(Hk)
        Hk = reshape(Hk, [Nr, Nt]);
    end
end