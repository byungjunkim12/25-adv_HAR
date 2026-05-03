% close all;
figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'ASR_remote.pdf';

acc_woNoise = 88.2;
acc_random_picker = 100/6;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2, 5, 10];
% acc_GAIL = [91.0, 91.0, 91.0, 91.0, 91.0, 88.5, 82.1, 76.5, 45.7, 19.2, 15.4, 10.7, 5.1];
ASR_GAIL = (acc_woNoise - [86.8, 86.8, 83.3, 74.8, 57.7, 11.5, 3.8, 3.4, 2.1, 1.3]) / acc_woNoise * 100;
% [86.8, 86.8, 86.3, 85.0, 79.9, 69.7, 48.7, 38.9, 21.4, 16.2]
% [86.8, 86.8, 83.3, 74.8, 57.7, 11.5, 3.8, 3.4, 2.1, 1.3]
ASR_CW = (acc_woNoise - [88.5, 87.6, 85.5, 81.6, 61.5, 44.0, 33.8, 30.8, 22.6, 21.4]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [88.0, 87.6, 87.6, 86.8, 83.3, 62.8, 52.6, 44.0, 32.5, 23.9]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [87.2, 87.2, 87.2, 86.3, 78.6, 65.0, 51.7, 38.9, 22.6, 15.0]) / acc_woNoise * 100;
ASR_BC = (acc_woNoise - [86.8, 86.8, 86.3, 85.9, 82.1, 71.8, 62.0, 43.6, 31.2, 23.1]) / acc_woNoise * 100;
ASR_rand = (acc_woNoise - [87.6, 87.6, 87.6, 87.2, 85.9, 85.0, 78.2, 45.3, 20.5, 20.1]) / acc_woNoise * 100;

fig = figure;
set(gcf, 'Position', [640,800,1500,430]);
subfig = subplot(1, 3, 1);
% yline(acc_woNoise, '--', 'LineWidth', 3); 
hold on;
gail_plot = semilogx(10*log10(noiseAmpRatioVec), ASR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3); hold on;
semilogx(10*log10(noiseAmpRatioVec), ASR_CW, '--s', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_blackFGM, '--x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_univFGM, '-.x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_BC, '--v', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_rand, '--*', 'MarkerSize', 15, 'LineWidth', 3);
yline(ASR_random_picker, '--', 'LineWidth', 6);
% uistack(gail_plot,'top')

% xlim([.01 10.1]);
ylim([0 100.1]);
grid on;
set(gca,'GridColor',[0.0 0.0 0.0])

% xlabel('Avg. $$||\mathcal{A}||_F/||\mathcal{H}||_F$$ (dB)', 'Interpreter', 'latex');
ylabel('ASR (%)');
xlabel('PSR (dB)', 'Interpreter', 'latex', 'FontSize', 18);
yticks([0 20 40 60 80 100]);
set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
% set(gca,'yticklabels',[]);

theme(fig,"light");
% yticks([0 20 40 60 80 100]);
fontsize(24, "points")

% subfig = subplot(1, 3, 1);
% title('TAR (1\times3 SIMO)', 'FontSize', 24);
% subfig.Position(2) = subfig.Position(2) + 0.12;
% subfig.Position(4) = subfig.Position(4) - 0.16;
% subfig.Position(1) = subfig.Position(1) + 0.035;
% 
% exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');
