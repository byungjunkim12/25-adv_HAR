% close all;
figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
% figure_file_name = 'ASR_remote.pdf';

acc_woNoise = 82.4;
acc_random_picker = 100/5;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

% noiseAmpRatioVec = [1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2, 5, 10];
ASR_GAIL        = (acc_woNoise - [81.6, 80.0, 77.6, 72.8, 65.6, 41.2, 24.2, 14.8, 8.8, 7.8]) / acc_woNoise * 100;
ASR_GAIL_woMIMO = (acc_woNoise - [80.3, 74.6, 70.0, 64.7, 52.1, 32.8, 25.6, 13.3, 10.6, 9.2]) / acc_woNoise * 100;

ASR_CW          = (acc_woNoise - [79.2, 79.2, 74.4, 65.6, 60.8, 52.8, 41.2, 36.2, 24.6, 15.6]) / acc_woNoise * 100;
ASR_blackFGM    = (acc_woNoise - [82.4, 80.0, 76.8, 72.0, 60.8, 45.6, 26.4, 14.4, 10.4, 8.8]) / acc_woNoise * 100;
ASR_univFGM     = (acc_woNoise - [80.8, 78.4, 73.6, 68.8, 59.2, 38.4, 20.0, 6.4, 6.4, 5.6]) / acc_woNoise * 100;
ASR_BC          = (acc_woNoise - [81.6, 80.8, 78.4, 70.4, 62.4, 40.8, 27.2, 18.4, 11.2, 10.4]) / acc_woNoise * 100;
ASR_rand        = (acc_woNoise - [82.4, 82.4, 81.6, 80.0, 79.2, 75.2, 67.2, 51.2, 28.8, 24.0]) / acc_woNoise * 100;

% fig = figure; set(gcf, 'Position', [640,800,1500,430]);
subfig = subplot(1, 3, 3);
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
% uistack(gail_plot,'top')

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
leg_obj = legend({'GRAW', ...
    'C&W', ...
    'Black-box FGM', ...
    'Universal FGM', ...
    'Behavioral cloning', ...
    'Random noise'},...
    'FontSize', 20, ...
    'NumColumns', 6);

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');

% leg_obj.FontSize = 20;
% title('RUAR (2\times2 MIMO)', 'FontSize', 24);
% subfig.Position(2) = subfig.Position(2) + 0.12;
% subfig.Position(4) = subfig.Position(4) - 0.16;
% subfig.Position(1) = subfig.Position(1) - 0.035;

% leg_obj = legend({'GRAW', ...
%     'Oracle'},...
%     'FontSize', 19, ...
%     'NumColumns', 7);
