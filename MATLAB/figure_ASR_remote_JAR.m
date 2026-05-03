% close all;
figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
% figure_file_name = 'ASR_remote_JAR.pdf';

acc_woNoise = 94.1;
acc_random_picker = 100/6;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2, 5, 10];
ASR_GAIL        = (acc_woNoise - [91.9, 91.8, 91.4, 79.7, 43.3, 17.7, 9.8, 7.7, 7.2, 4.9]) / acc_woNoise * 100;
ASR_GAIL_woMIMO = (acc_woNoise - [87.6, 87.0, 85.0, 73.6, 41.3, 27.6, 13.8, 13.0, 11.6, 8.5]) / acc_woNoise * 100;
ASR_CW          = (acc_woNoise - [93.9, 92.5, 74.5, 62.3, 38.3, 30.9, 27.6, 23.4, 17.0, 13.6]) / acc_woNoise * 100;
ASR_blackFGM    = (acc_woNoise - [92.8, 92.0, 86.4, 72.8, 48.3, 17.6, 10.2, 10.2, 10.1, 9.2]) / acc_woNoise * 100;
ASR_univFGM     = (acc_woNoise - [93.3, 92.6, 84.0, 62.9, 41.5, 11.6, 9.4, 5.3, 1.3, 0.3]) / acc_woNoise * 100;
ASR_BC          = (acc_woNoise - [93.2, 92.8, 91.8, 89.9, 82.8, 54.6, 34.6, 25.8, 18.2, 16.6]) / acc_woNoise * 100;
ASR_rand        = (acc_woNoise - [93.5, 93.5, 93.5, 93.4, 92.9, 90.9, 74.9, 38.4, 18.9, 17.4]) / acc_woNoise * 100;

% fig = figure;
set(gcf, 'Position', [640,800,1500,430]);
subfig = subplot(1, 3, 2);
% yline(acc_woNoise, '--', 'LineWidth', 3);
hold on;
gail_plot = semilogx(10*log10(noiseAmpRatioVec), ASR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3); hold on;
semilogx(10*log10(noiseAmpRatioVec), ASR_CW, '--s', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_blackFGM, '--x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_univFGM, '-.x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_BC, '--v', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_rand, '--*', 'MarkerSize', 15, 'LineWidth', 3);
% semilogx(10*log10(noiseAmpRatioVec), ASR_GAIL_woMIMO, '--*', 'MarkerSize', 15, 'LineWidth', 3);
yline(ASR_random_picker, '--', 'LineWidth', 6); 
uistack(gail_plot,'top')

% xlim([-30.1 10.1]);
ylim([0 100.1]);
grid on;

% xlabel('Avg. $$||\mathcal{A}||_F/||\mathcal{H}||_F$$ (dB)', 'Interpreter', 'latex');
% ylabel('ASR (%)');
xlabel('PSR (dB)', 'Interpreter', 'latex', 'FontSize', 14);
% theme(fig,"light");
yticks([0 20 40 60 80 100]);
set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
set(gca,'yticklabels',[]);

fontsize(24, "points")

% leg_obj = legend({'GRAW', ...
%     'Oracle'},...
%     'FontSize', 19, ...
%     'NumColumns', 7);

% subfig = subplot(1, 3, 2);
% title('JAR (1\times3 SIMO)', 'FontSize', 24);
% subfig.Position(2) = subfig.Position(2) + 0.12;
% subfig.Position(4) = subfig.Position(4) - 0.16;
