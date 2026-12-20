figure_save_path = './figure/';
figure_file_name = 'fig9a_ASR_models.pdf';
acc_woNoise = 60.0;
acc_random_picker = 100/5;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [0.1, 0.2, 0.5, 1.0];

ASR_GAIL = (acc_woNoise - [33.3, 22.0, 14.0, 13.3]) / acc_woNoise * 100;
ASR_CW = (acc_woNoise - [52.7, 42.7, 42.0, 37.3]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [38.7, 31.3, 22.0, 20.7]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [32.0, 20.0, 18.7, 18.0]) / acc_woNoise * 100;
ASR_BC_BiLSTM = (acc_woNoise - [40.7, 31.3, 22.7, 22.7]) / acc_woNoise * 100; 
ASR_rand = (acc_woNoise - [46.0, 38.0, 26.7, 22.7]) / acc_woNoise * 100;

% fig = figure('Position', [300 500 2700 450]);
subfig = subplot(1,6,5); hold on;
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
title('RUAR, Model E');

set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
set(gca,'yticklabels',[]);
    
grid on;

xlabel('PSR (dB)', 'Interpreter', 'latex');
% ylabel('Accuracy (%)');
fontsize(24, "points");

% subfig = subplot(1,6,5);
% subfig.Position(2) = subfig.Position(2) + 0.1;
% subfig.Position(4) = subfig.Position(4) - 0.1;
% subfig.Position(1) = subfig.Position(1) - 0.04;
% 
% exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');
