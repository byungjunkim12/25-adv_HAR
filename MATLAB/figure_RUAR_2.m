figure_save_path = './figure/';
figure_file_name = 'fig9a_ASR_models.pdf';
acc_woNoise = 100.0;
acc_random_picker = 100/5;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [0.1, 0.2, 0.5, 1.0];

ASR_GAIL = (acc_woNoise - [44.7, 22.3, 20.3, 20.0]) / acc_woNoise * 100;
ASR_CW = (acc_woNoise - [96.0, 76.3, 27.7, 21.7]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [98.7, 96.0, 79.7, 62.7]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [99.7, 96.0, 87.3, 69.7]) / acc_woNoise * 100;
ASR_BC_BiLSTM = (acc_woNoise - [71.0, 38.0, 22.0, 20.3]) / acc_woNoise * 100; 
ASR_rand = (acc_woNoise - [95.7, 76.7, 50.0, 35.3]) / acc_woNoise * 100;

fig = figure('Position', [300 500 3240 450]);
subfig = subplot(1,6,6); hold on;
theme(fig,"light");
semilogx(10*log10(noiseAmpRatioVec), ASR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_CW, '--s', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_blackFGM, '--x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_univFGM, ':x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_BC_BiLSTM, '--v', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_rand, '--*', 'MarkerSize', 15, 'LineWidth', 3);
% yline(ASR_random_picker, '--', 'LineWidth', 6); hold on;

xlim([-10.01 0.01]);
ylim([0 100]);
yticks([0 20 40 60 80 100]);
xticks([-10 -7 -3 0]);
title('RUAR, Model F');

set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
set(gca,'yticklabels',[]);
    
grid on;

xlabel('PSR (dB)', 'Interpreter', 'latex');
% ylabel('Accuracy (%)');
fontsize(24, "points");

% subfig = subplot(1,6,6);
% subfig.Position(2) = subfig.Position(2) + 0.1;
% subfig.Position(4) = subfig.Position(4) - 0.1;
% subfig.Position(1) = subfig.Position(1) - 0.06;

% exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');
