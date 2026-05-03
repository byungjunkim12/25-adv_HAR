% close all;
figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'ASR_digital.pdf';

acc_woNoise = 88.0;
acc_random_picker = 100/6;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2, 5, 10];
ASR_GAIL = (acc_woNoise - [86.8, 86.8, 84.2, 75.2, 56.4, 13.7, 5.1, 3.4, 1.7, 1.3]) / acc_woNoise * 100;

ASR_WiCAM = (acc_woNoise - [87.2, 87.2, 85.9, 83.3, 80.3, 71.4, 56.8, 38.9, 31.2, 28.2]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [87.6, 87.6, 85.5, 81.2, 65.8, 41.0, 26.5, 12.4, 10.7, 9.0]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [86.8, 86.8, 86.3, 82.5, 67.1, 19.7, 6.8, 6.4, 0.0, 0.0]) / acc_woNoise * 100;
% ASR_BC = (acc_woNoise - [86.8, 86.8, 86.8, 83.8, 74.8, 60.7, 38.9, 15.4, 5.1, 3.4]) / acc_woNoise * 100;
% ASR_rand = (acc_woNoise - [87.6, 87.6, 87.6, 87.6, 87.2, 83.8, 74.8, 44.0, 21.8, 15.8]) / acc_woNoise * 100;

fig = figure; theme(fig,"light");
set(gcf, 'Position', [640,800,1500,430]);

subfig = subplot(1, 3, 1);
hold on;
gail_plot = semilogx(10*log10(noiseAmpRatioVec), ASR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3); hold on;
semilogx(10*log10(noiseAmpRatioVec), ASR_WiCAM, '--s', 'MarkerSize', 20, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_blackFGM, '--x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_univFGM, '-.x', 'MarkerSize', 15, 'LineWidth', 3);
% semilogx(10*log10(noiseAmpRatioVec), ASR_rand, '--*', 'MarkerSize', 15, 'LineWidth', 3);
yline(ASR_random_picker, '--', 'LineWidth', 6); 

% xlim([.01 10.1]);
ylim([0 100.1]);
grid on;
% set(gca,'GridColor',[0.0 0.0 0.0])

% xlabel('Avg. $$||\mathcal{A}||_F/||\mathcal{H}||_F$$ (dB)', 'Interpreter', 'latex');
ylabel('ASR (%)');
xlabel('PSR (dB)', 'Interpreter', 'latex', 'FontSize', 18);
set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);

% theme(fig,"light");
yticks([0 20 40 60 80 100]);

fontsize(24, "points")
legend({'GRAW (remote attack)' ...
    'WiCAM', ...
    'Black-box FGM', ...
    'Universal FGM'},...
    'FontSize', 20, ...
    'NumColumns', 5);
% uistack(gail_plot,'top')
% , ...
    % BackgroundAlpha=.8
% set(gcf, 'Position', [640,800,550,400]);

% subfig = subplot(1, 3, 1);
% title('TAR (1\times3 SIMO, 5 GHz)', 'FontSize', 24);
% subfig.Position(2) = subfig.Position(2) + 0.12;
% subfig.Position(4) = subfig.Position(4) - 0.16;
% subfig.Position(1) = subfig.Position(1) + 0.035;
% 
exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');