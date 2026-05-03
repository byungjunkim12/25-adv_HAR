figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'ASR_Oracle.pdf';

noiseAmpRatioVec = [1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2, 5, 10];

acc_woNoise_JAR = 94.1;
acc_random_picker = 100/6;
ASR_random_picker_JAR = (1 - acc_random_picker / acc_woNoise) * 100;
ASR_JAR_GAIL        = (acc_woNoise_JAR - [91.9, 91.8, 91.4, 79.7, 43.3, 17.7, 9.8, 7.7, 7.2, 4.9]) / acc_woNoise_JAR * 100;
ASR_JAR_GAIL_woMIMO = (acc_woNoise_JAR - [87.6, 87.0, 85.0, 73.6, 41.3, 27.6, 13.8, 13.0, 11.6, 8.5]) / acc_woNoise_JAR * 100;

acc_woNoise_RUAR = 85.4;
acc_random_picker = 100/5;
ASR_random_picker_RUAR = (1 - acc_random_picker / acc_woNoise) * 100;
ASR_RUAR_GAIL        = (acc_woNoise_RUAR - [81.6, 80.0, 77.6, 72.8, 65.6, 41.2, 24.2, 14.8, 8.8, 7.8]) / acc_woNoise_RUAR * 100;
ASR_RUAR_GAIL_woMIMO = (acc_woNoise_RUAR - [80.3, 74.6, 70.0, 64.7, 52.1, 32.8, 25.6, 13.3, 10.6, 9.2]) / acc_woNoise_RUAR * 100;


fig = figure;
set(gcf, 'Position', [640,800,1000,300]);
ax1 = subplot(1, 2, 1);
hold on;

semilogx(10*log10(noiseAmpRatioVec), ASR_JAR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3); hold on;
semilogx(10*log10(noiseAmpRatioVec), ASR_JAR_GAIL_woMIMO, '--*', 'MarkerSize', 15, 'LineWidth', 3);
yline(ASR_random_picker_JAR, '--', 'LineWidth', 6); 

xlabel('PSR (dB)', 'Interpreter', 'latex', 'FontSize', 14);
yticks([0 25 50 75 100]);
ylim([0 100.1]);

ylabel({'Attack Success','Ratio (ASR) (%)'}, 'FontSize', 24);
title('JAR (1\times3 SIMO, 2.4 GHz)', 'FontSize', 24);

theme(fig,"light");
grid on;
set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);


ax2 = subplot(1, 2, 2);
hold on;

semilogx(10*log10(noiseAmpRatioVec), ASR_RUAR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3); hold on;
semilogx(10*log10(noiseAmpRatioVec), ASR_RUAR_GAIL_woMIMO, '--*', 'MarkerSize', 15, 'LineWidth', 3);
yline(ASR_random_picker_RUAR, '--', 'LineWidth', 6); 

yticks([0 25 50 75 100]);
ylim([0 100.1]);
xlabel('PSR (dB)', 'Interpreter', 'latex', 'FontSize', 14);
title('RUAR (2\times2 MIMO, 2.4 GHz)', 'FontSize', 24);
grid on;
set(gca,'GridColor',[0.0 0.0 0.0])
set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
set(gca,'yticklabels',[]);

fontsize(20, "points")

leg_obj = legend({'GRAW', ...
    'LTF-Oracle'},...
    'FontSize', 19, ...
    'NumColumns', 1);

% 
subfig = subplot(1, 2, 1);
subfig.Position(1) = subfig.Position(1) + 0.06;
% 
% subfig = subplot(1, 2, 2);

ax1.Position = [0.12, 0.22, 0.38, 0.65];
ax2.Position = [0.54, 0.22, 0.38, 0.65];


exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');