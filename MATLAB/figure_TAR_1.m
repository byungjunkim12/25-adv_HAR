figure_save_path = '/Users/byungjun/Google Drive/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'ASR_models.pdf';

acc_woNoise = 93.5;
acc_random_picker = 100/6;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [0.1, 0.2, 0.5, 1.0];
ASR_GAIL = (acc_woNoise - [75.8, 63.1, 44.6, 22.5]) / acc_woNoise * 100;
ASR_CW = (acc_woNoise - [82.7, 72.1, 60.4, 50.0]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [81.5, 64.5, 49.5, 37.9]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [82.7, 72.1, 60.4, 50.0]) / acc_woNoise * 100;
ASR_BC_BiLSTM = (acc_woNoise - [86.1, 76.9, 67.2, 43.2]) / acc_woNoise * 100;
ASR_rand = (acc_woNoise - [91.6, 82.6, 66.3, 43.4]) / acc_woNoise * 100;

% fig = figure('Position', [900 500 950 450]);
subfig = subplot(1,5,1);
% theme(fig,"light");
% yline(ASR_woNoise, '--', 'LineWidth', 3);
hold on;
% semilogx(10*log10(noiseAmpRatioVec), acc_wNoise_whiteGAIL, '--o', 'MarkerSize', 20, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_CW, '--s', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_blackFGM, '--x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_univFGM, ':x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_BC_BiLSTM, '-.v', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_rand, '-.*', 'MarkerSize', 15, 'LineWidth', 3);
% yline(ASR_random_picker, '--', 'LineWidth', 6); 
% , 'Color', [.2, .8, .2]
xlim([-10.01 0.01]);
ylim([0 100]);
xticks([-10 -7 -3 0]);
yticks([0 20 40 60 80 100]);

set(gca, ...
    'GridColor', 'k', ...
    'GridAlpha', .5);

grid on;

xlabel('PSR (dB)', 'Interpreter', 'latex');
ylabel('ASR (%)');
title('TAR, Model A');
fontsize(30, "points")

h = legend({'GRAW', ...
    'C&W', ...
    'Black-box FGM', ...
    'Universal FGM', ...    
    'Behavioral cloning', ...
    'Random jamming'},...
    "FontSize", 28);
% , ...
    % BackgroundAlpha=.8
h.NumColumns = 6;

% subfig = subplot(1,5,1);
% subfig.Position(2) = subfig.Position(2) + 0.1;
% subfig.Position(4) = subfig.Position(4) - 0.1;
% subfig.Position(1) = subfig.Position(1) + 0.04;

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');
