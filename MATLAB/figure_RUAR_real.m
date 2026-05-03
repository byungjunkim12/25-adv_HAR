close all;
figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'ASR_BER_demo.pdf';

%% 공통 데이터
% 52.5, 36.0, 26.0
acc_woNoise_real = 68.6;
ASR_GAIL_real = (acc_woNoise_real - [58.8, 56.0, 54.5, 44.8, 32.0, 30.0, 28.0, 16.0, 16.0]) / acc_woNoise_real * 100;
acc_woNoise = 85.0;
ASR_GAIL = (acc_woNoise - [84.7, 82.3, 73.7, 61.0, 55.0, 49.0, 34.7, 26.3, 23.0]) / acc_woNoise * 100;
BER_coded_GAIL_real = [1e-5, 1e-5, 0.0002, 0.0003, 0.0003, 0.0038, 0.0068, 0.0797, 0.148];
PER_GAIL_real       = [1e-5, 1e-5, 0.0005, 0.00136, 0.0034, 0.0066, 0.2767, 0.84, 0.9768];
PSR = 1 - PER_GAIL_real;

xPos    = [-3.5, -2.0, -0.5, 1, 2, 3, 4, 5, 6];
xLabels = {'-20', '-15', '-10', '-5', '-4', '-3', '-2', '-1', '0'};
xLimNew = [-4.0, 6.5];

%% Figure generate
fig = figure; theme(fig, "light");
set(gcf, 'Position', [640, 200, 1000, 600]);

%% ── subplot(2,1,1): ASR ──────────────────────────────────
axA = subplot(2, 1, 1);
bar(axA, xPos, ASR_GAIL_real, 0.5, 'FaceColor', [0.2 0.8 0.2]); hold(axA, 'on');
plot(axA, xPos, ASR_GAIL, 'LineWidth', 2, 'Marker', 'o', 'MarkerSize', 10, 'Color', [0.2 0.2 0.2]);
axA.XLim       = xLimNew;
axA.XTick      = xPos;
axA.XTickLabel = {"", "", "", "", "", "", "", "", ""};
axA.YLim       = [0, 100.1];
axA.YTick      = [0, 25, 50, 75, 100];
axA.Color      = 'none';
axA.Box        = 'off';
axA.FontSize   = 18;
axA.GridColor  = 'k';
axA.GridAlpha  = 0.5;
axA.GridLineWidth = 1.0;

grid(axA, 'on');
ylabel(axA, 'ASR (%)', 'FontSize', 24);
% xlabel(axA, 'PSR (dB)', 'FontSize', 18);
title(axA, 'RUAR (2\times2 MIMO, 2.4 GHz)', 'FontSize', 24);
legend(axA, {'Real-time Demo', 'Offline processing'}, 'FontSize', 20);

%% ── subplot(2,1,2): BER + PSR bar ───────────────────────
axBER = subplot(2, 1, 2);
p2 = plot(axBER, xPos, BER_coded_GAIL_real, ...
    'LineWidth', 2, 'Marker', 'o', 'MarkerSize', 10, 'Color', [0.8 0.2 0.2]);
axBER.YScale        = 'log';
axBER.YLim          = [1e-5, 1.0];
axBER.YTick         = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0];
axBER.XLim          = xLimNew;
axBER.XTick         = xPos;
axBER.XTickLabel    = xLabels;
axBER.YAxisLocation = 'right';
axBER.Color         = 'none';
axBER.Box           = 'off';
axBER.FontSize      = 18;
axBER.GridColor     = 'k'; 
axBER.GridAlpha     = 0.5; 
axBER.GridLineWidth = 1.0; 
ylabel(axBER, 'BER', 'FontSize', 24);      
xlabel(axBER, 'PSR (dB)', 'FontSize', 24); 

grid(axBER, 'on');
ylabel(axBER, 'BER', 'FontSize', 24);
xlabel(axBER, 'PSR (dB)', 'FontSize', 24);

% PSR bar를 axBER 위치에 겹치기
subpos = axBER.Position;
axPSR = axes(fig, 'Position', subpos);
p3 = bar(axPSR, xPos, PSR, 0.5, 'FaceColor', [0.3 0.5 0.9]);
axPSR.YAxisLocation = 'left';
axPSR.YLim          = [0.0, 1];
axPSR.XLim          = xLimNew;
axPSR.XTick         = [];
axPSR.YTick         = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
axPSR.Color         = 'none';
axPSR.Box           = 'off';
axPSR.FontSize      = 18;
ylabel(axPSR, 'Packet success rate', 'FontSize', 22);

uistack(axPSR, 'bottom');
uistack(axBER, 'top');
linkaxes([axPSR, axBER], 'x');
legend(axBER, [p2, p3], {'BER', 'Packet success rate'}, 'FontSize', 20, 'Location', 'northwest');

axBER.Position = subpos;
axPSR.Position = subpos;

posA   = axPSR.Position;
posB   = axBER.Position;
gap = 0.42;
newBottom = posA(2) - posB(4) + gap;
posB(2) = newBottom;

axBER.Position = posB;
axPSR.Position = posB;

%% 저장
exportgraphics(fig, fullfile(figure_save_path, figure_file_name), 'ContentType', 'vector');