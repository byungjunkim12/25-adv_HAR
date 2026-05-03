figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'ASR_digital.pdf';

acc_woNoise = 82.4;
acc_random_picker = 100/5;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2, 5, 10];
ASR_GAIL = (acc_woNoise - [81.6, 80.0, 77.6, 72.8, 65.6, 41.2, 24.2, 14.8, 8.8, 7.8]) / acc_woNoise * 100;
                           
ASR_WiCAM = (acc_woNoise - [80.8, 80.8, 80.0, 75.2, 71.2, 59.2, 54.4, 40.8, 33.6, 30.4]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [81.6, 81.6, 75.2, 64.0, 56.0, 38.4, 21.6, 18.4, 16.8, 16.0]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [80.0, 78.4, 73.6, 68.8, 54.4, 27.2, 17.6, 16.0, 12.0, 10.4]) / acc_woNoise * 100;

% fig = figure; set(gcf, 'Position', [640,800,1500,430]); theme(fig,"light");
subfig = subplot(1, 3, 3);
hold on;
gail_plot = semilogx(10*log10(noiseAmpRatioVec), ASR_GAIL, '-o', 'MarkerSize', 15, 'LineWidth', 3); hold on;
semilogx(10*log10(noiseAmpRatioVec), ASR_WiCAM, '--s', 'MarkerSize', 20, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_blackFGM, '--x', 'MarkerSize', 15, 'LineWidth', 3);
semilogx(10*log10(noiseAmpRatioVec), ASR_univFGM, '-.x', 'MarkerSize', 15, 'LineWidth', 3);
yline(ASR_random_picker, '--', 'LineWidth', 6); 
uistack(gail_plot,'top')

% xlim([.01 10.1]);
ylim([0 100.1]);
grid on;
% set(gca,'GridColor',[0.0 0.0 0.0])

xlabel('PSR (dB)', 'Interpreter', 'latex', 'FontSize', 14);
yticks([0 20 40 60 80 100]);
set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
set(gca,'yticklabels',[]);
grid on;

fontsize(24, "points")

% subfig = subplot(1, 3, 3);
% title('RUAR (2\times2 MIMO)', 'FontSize', 24);
% subfig.Position(2) = subfig.Position(2) + 0.12;
% subfig.Position(4) = subfig.Position(4) - 0.16;
% subfig.Position(1) = subfig.Position(1) - 0.035;