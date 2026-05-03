figure_save_path = '/Users/byungjun/Google Drive/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'ASR_TAR_2.pdf';

acc_woNoise = 96.9;
acc_random_picker = 100/6;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [0.1, 0.2, 0.5, 1.0];
ASR_GAIL = (acc_woNoise - [69.5, 54.5, 25.9, 17.3]) / acc_woNoise * 100;
ASR_CW = (acc_woNoise - [71.9, 67.4, 53.3, 47.1]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [81.9, 67.4, 49.8, 40.3]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [93.5, 90.5, 82.0, 69.0]) / acc_woNoise * 100;
ASR_BC_BiLSTM = (acc_woNoise - [65.2, 48.1, 37.9, 26.0]) / acc_woNoise * 100; 
ASR_rand = (acc_woNoise - [89.1, 70.3, 38.4, 27.1]) / acc_woNoise * 100;

subfig = subplot(1,5,2);

theme(fig,"light");
% yline(acc_woNoise, '--', 'LineWidth', 2);
hold on;
semilogx(10*log10(noiseAmpRatioVec), ASR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_CW, '--s', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_blackFGM, '--x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_univFGM, ':x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_BC_BiLSTM, '-.v', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_rand, '-.*', 'MarkerSize', 15, 'LineWidth', 3);
% yline(ASR_random_picker, '--', 'LineWidth', 6); 

xlim([-10.01 0.01]);
yticks([0 20 40 60 80 100]);
xticks([-10 -7 -3 0]);
title('TAR, Model B');

set(gca,'yticklabels',[], ...
    'GridColor', 'k', ...
    'GridAlpha', .5);

grid on;

xlabel('PSR (dB)', 'Interpreter', 'latex');
% ylabel('Accuracy (%)');
fontsize(24, "points");

% subfig = subplot(1,5,2);
% subfig.Position(2) = subfig.Position(2) + 0.1;
% subfig.Position(4) = subfig.Position(4) - 0.1;
% subfig.Position(1) = subfig.Position(1) + 0.02;

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');
