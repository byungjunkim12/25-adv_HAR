% close all;
figure_save_path = '/Users/byungjun/Google Drive/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'ASR_defense.pdf';

acc_woNoise = 91.2;
acc_random_picker = 100/6;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;


noiseAmpRatioVec = [1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2, 5, 10];
ASR_GRAW = (91.6 - [91.0, 90.2, 87.2, 81.2, 62.4, 44.4, 38.5, 31.6, 23.9, 21.4]) / acc_woNoise * 100;

ASR_CW = (acc_woNoise - [91.1, 91.1, 91.1, 90.7, 87.3, 74.7, 62.9, 57.4, 44.3, 29.1]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [91.0, 91.0, 85.2, 78.9, 64.2, 46.4, 41.8, 31.6, 28.0, 14.5]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [90.2, 90.2, 89.7, 89.7, 88.5, 80.8, 63.2, 53.0, 44.4, 35.0]) / acc_woNoise * 100;
ASR_BC = (acc_woNoise - [91.0, 90.6, 89.7, 88.0, 83.8, 72.2, 56.0, 43.2, 34.2, 27.8]) / acc_woNoise * 100;

fig = figure;
set(gcf, 'Position', [640,800,1000,430]);
subfig = subplot(1, 2, 1);
% yline(acc_woNoise, '--', 'LineWidth', 3); 
hold on;
% semilogx(10*log10(noiseAmpRatioVec), ASR_woDefense, '-o', 'MarkerSize', 15, 'LineWidth', 3); hold on;
semilogx(10*log10(noiseAmpRatioVec), ASR_GRAW, '-o', 'MarkerSize', 15, 'LineWidth', 3);

semilogx(10*log10(noiseAmpRatioVec), ASR_CW, '--s', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_blackFGM, '--x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_univFGM, '-.x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_BC, '--v', 'MarkerSize', 15, 'LineWidth', 3);
% semilogx(10*log10(noiseAmpRatioVec), ASR_rand, '--*', 'MarkerSize', 15, 'LineWidth', 3);
% yline(ASR_random_picker, '--', 'LineWidth', 6);
% uistack(gail_plot,'top')

% xlim([.01 10.1]);
ylim([0 100.1]);
grid on;
set(gca,'GridColor',[0.0 0.0 0.0])

% xlabel('Avg. $$||\mathcal{A}||_F/||\mathcal{H}||_F$$ (dB)', 'Interpreter', 'latex');
ylabel('ASR (%)');
xlabel('PSR (dB)', 'Interpreter', 'latex', 'FontSize', 18);
title('Adversarial training');
yticks([0 20 40 60 80 100]);
set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
% set(gca,'yticklabels',[]);

theme(fig,"light");
% yticks([0 20 40 60 80 100]);
fontsize(24, "points")

% leg_obj = legend({'GRAW', 'C&W', 'Black-box FGM', 'Universal FGM', 'Behavioral Cloning'},...
%     'FontSize', 16, ...
%     'NumColumns', 5);

subfig = subplot(1, 2, 1);
subfig.Position(2) = subfig.Position(2) + 0.12;
subfig.Position(4) = subfig.Position(4) - 0.12;
subfig.Position(1) = subfig.Position(1) + 0.03;

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');
