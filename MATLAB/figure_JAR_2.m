figure_save_path = '/Users/byungjun/Google Drive/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'ASR_models.pdf';

acc_woNoise = 95.3;
acc_random_picker = 100/6;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [0.1, 0.2, 0.5, 1.0];
ASR_GAIL = (acc_woNoise - [91.8, 67.17, 32.81, 16.12]) / acc_woNoise * 100;
ASR_CW = (acc_woNoise - [83.4, 77.0, 72.0, 50.2]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [93.7, 72.3, 34.0, 21.7]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [78.9, 67.4, 48.5, 22.7]) / acc_woNoise * 100;
ASR_BC_BiLSTM = (acc_woNoise - [93.2, 94.69, 90.69, 79.58]) / acc_woNoise * 100; 
ASR_rand = (acc_woNoise - [92.8, 85.9, 36.88, 23.4]) / acc_woNoise * 100;

% fig = figure('Position', [300 500 2250 450]);
subfig = subplot(1,5,4); hold on;
theme(fig,"light");
semilogx(10*log10(noiseAmpRatioVec), ASR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_CW, '--s', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_blackFGM, '--x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_univFGM, ':x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_BC_BiLSTM, '--v', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_rand, '--*', 'MarkerSize', 15, 'LineWidth', 3);
% yline(ASR_random_picker, '--', 'LineWidth', 6); hold on;

xlim([-10.01 0.01]);
yticks([0 20 40 60 80 100]);
xticks([-10 -7 -3 0]);
title('JAR, Model D');

set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
set(gca,'yticklabels',[]);
    
grid on;

xlabel('PSR (dB)', 'Interpreter', 'latex');
% ylabel('Accuracy (%)');
fontsize(24, "points");

% subfig = subplot(1,5,4);
% subfig.Position(2) = subfig.Position(2) + 0.1;
% subfig.Position(4) = subfig.Position(4) - 0.1;
% subfig.Position(1) = subfig.Position(1) - 0.02;