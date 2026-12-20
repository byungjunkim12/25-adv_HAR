figure_save_path = './figure/';
figure_file_name = 'fig8_ASR_4act.pdf';
% close all;
acc_woNoise = 86.8;
acc_random_picker = 100/6;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2, 5, 10];
ASR_GAIL = (acc_woNoise - [86.8, 86.8, 86.3, 79.9, 66.7, 52.6, 47.0, 15.4, 14.5, 12.8]) / acc_woNoise * 100;
ASR_CW = (acc_woNoise - [86.3, 86.3, 85.9, 85.9, 81.6, 71.4, 62.0, 49.1, 12.8, 9.0]) / acc_woNoise * 100;
% ASR_blackFGM = (acc_woNoise - [89.1, 89.1, 88.5, 85.3, 79.5, 56.3, 33.3, 30.1, 24.4, 23.1]) / acc_woNoise * 100;
% ASR_univFGM = (acc_woNoise - [89.1, 88.5, 87.8, 86.2, 82.1, 49.2, 25.0, 22.4, 22.4, 21.2]) / acc_woNoise * 100;
ASR_BC = (acc_woNoise - [86.8, 86.8, 86.8, 86.8, 79.5, 55.1, 42.7, 16.2, 15.4, 12.0]) / acc_woNoise * 100;
ASR_rand = (acc_woNoise - [86.8, 86.8, 86.8, 86.8, 86.8, 84.2, 77.8, 45.3, 20.9, 20.9]) / acc_woNoise * 100;

subfig = subplot(1, 2, 2);
% yline(acc_woNoise, '--', 'LineWidth', 3);
hold on;
gail_plot = semilogx(10*log10(noiseAmpRatioVec), ASR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3); hold on;
semilogx(10*log10(noiseAmpRatioVec), ASR_CW, '--s', 'MarkerSize', 15, 'LineWidth', 3);
% semilogx(10*log10(noiseAmpRatioVec), ASR_blackFGM, '--x', 'MarkerSize', 15, 'LineWidth', 3);
% semilogx(10*log10(noiseAmpRatioVec), ASR_univFGM, '-.x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_BC, '--v', 'MarkerSize', 15, 'LineWidth', 3, 'Color', [0.4660 0.6740 0.1880]);
semilogx(10*log10(noiseAmpRatioVec), ASR_rand, '--*', 'MarkerSize', 15, 'LineWidth', 3, 'Color', [0.3010 0.7450 0.9330]);
yline(ASR_random_picker, '--', 'LineWidth', 6);
% uistack(gail_plot,'top')

% xlim([.01 10.1]);
ylim([0 100.1]);
grid on;
set(gca,'GridColor',[0.0 0.0 0.0])

% xlabel('Avg. $$||\mathcal{A}||_F/||\mathcal{H}||_F$$ (dB)', 'Interpreter', 'latex');
% ylabel('ASR (%)');
xlabel('PSR (dB)', 'Interpreter', 'latex', 'FontSize', 18);
yticks([0 20 40 60 80 100]);
yticklabels(['', '', '', '', '']);
set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
% set(gca,'yticklabels',[]);

theme(fig,"light");
fontsize(24, "points")
title('Surrogate: 4, Target: 6', 'FontSize', 24, 'FontWeight', 'normal')

subfig = subplot(1, 2, 2);

subfig.Position(2) = subfig.Position(2) + 0.1;
subfig.Position(4) = subfig.Position(4) - 0.1;

h = legend({'GRAW', ...
    'C&W', ...
    'Behavioral cloning', ...
    'Random noise'},...
    "FontSize", 20);
h.NumColumns = 4;

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');
