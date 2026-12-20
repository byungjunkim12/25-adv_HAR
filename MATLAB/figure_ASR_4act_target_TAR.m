figure_save_path = './figure/';
figure_file_name = 'fig8_ASR_4act.pdf';
% close all;

acc_woNoise = 91.7;
acc_random_picker = 100/4;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2, 5, 10];
ASR_GAIL = (acc_woNoise - [91.7, 91.7, 90.7, 85.9, 78.2, 32.6, 25.6, 15.4, 9.0, 8.3]) / acc_woNoise * 100;
ASR_CW = (acc_woNoise - [91.0, 90.4, 89.1, 86.5, 77.6, 44.9, 26.3, 25.0, 25.0, 25.0]) / acc_woNoise * 100;
% ASR_blackFGM = (acc_woNoise - [89.1, 89.1, 88.5, 85.3, 79.5, 56.3, 33.3, 30.1, 24.4, 23.1]) / acc_woNoise * 100;
% ASR_univFGM = (acc_woNoise - [89.1, 88.5, 87.8, 86.2, 82.1, 49.2, 25.0, 22.4, 22.4, 21.2]) / acc_woNoise * 100;
ASR_BC = (acc_woNoise - [91.7, 91.0, 89.1, 87.8, 85.6, 71.8, 64.7, 46.2, 30.1, 18.6]) / acc_woNoise * 100;
ASR_rand = (acc_woNoise - [90.4, 89.1, 89.1, 89.1, 88.5, 84.6, 80.8, 62.2, 28.2, 26.9]) / acc_woNoise * 100;

fig = figure;
set(gcf, 'Position', [640,800,1000,350]);
subfig = subplot(1, 2, 1);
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
ylabel('ASR (%)');
xlabel('PSR (dB)', 'Interpreter', 'latex', 'FontSize', 18);
yticks([0 20 40 60 80 100]);
set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
% set(gca,'yticklabels',[]);

theme(fig,"light");
% yticks([0 20 40 60 80 100]);
fontsize(24, "points")

title('Surrogate: 6, Target: 4', 'FontSize', 24, 'FontWeight', 'normal')


% subfig = subplot(1, 2, 1);
% subfig.Position(1) = subfig.Position(1) + 0.06;
% subfig.Position(2) = subfig.Position(2) + 0.1;
% subfig.Position(4) = subfig.Position(4) - 0.1;
