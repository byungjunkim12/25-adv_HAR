figure_save_path = '/Users/byungjun/Google Drive/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'ASR_JAR_1.pdf';

acc_woNoise = 91.5;
acc_random_picker = 100/6;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [0.1, 0.2, 0.5, 1.0];
ASR_GAIL = (acc_woNoise - [53.2, 35.9, 21.2, 17.4]) / acc_woNoise * 100;
ASR_CW = (acc_woNoise - [65.3, 38.8, 21.7, 17.9]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [67.9, 52.2, 41.9, 31.7]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [89.9, 74.4, 52.2, 36.6]) / acc_woNoise * 100;
ASR_BC_BiLSTM = (acc_woNoise - [56.2, 41.9, 19.9, 19.2]) / acc_woNoise * 100; 
ASR_rand = (acc_woNoise - [61.4, 48.0, 40.5, 40.0]) / acc_woNoise * 100;

subfig = subplot(1,5,3);
% theme(fig,"light");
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
title('JAR, Model C');

set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
set(gca,'yticklabels',[]);
    
grid on;

xlabel('PSR (dB)', 'Interpreter', 'latex');
% ylabel('Accuracy (%)');
fontsize(24, "points");

% subfig = subplot(1,5,3);
% subfig.Position(2) = subfig.Position(2) + 0.1;
% subfig.Position(4) = subfig.Position(4) - 0.1;

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');
