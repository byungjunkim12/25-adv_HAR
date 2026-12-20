figure_save_path = './figure/';
figure_file_name = 'fig7b_ASR_digital.pdf';
acc_woNoise = 94.1;
acc_random_picker = 100/6;
ASR_random_picker = (1 - acc_random_picker / acc_woNoise) * 100;

noiseAmpRatioVec = [1e-2, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2, 5, 10];
ASR_GAIL = (acc_woNoise - [91.9, 91.8, 91.4, 79.7, 43.3, 17.7, 9.8, 7.7, 7.2, 4.9]) / acc_woNoise * 100;
                           
ASR_WiCAM = (acc_woNoise - [93.4, 92.5, 89.4, 84.1, 73.1, 48.2, 32.0, 22.2, 18.7, 17.2]) / acc_woNoise * 100;
ASR_blackFGM = (acc_woNoise - [93.0, 91.9, 84.5, 68.0, 42.9, 14.3, 6.4, 6.1, 6.1, 3.9]) / acc_woNoise * 100;
ASR_univFGM = (acc_woNoise - [93.2, 92.1, 84.3, 60.3, 33.7, 16.7, 16.7, 11.1, 2.0, 0.0]) / acc_woNoise * 100;
ASR_BC = (acc_woNoise - [91.3, 90.9, 90.3, 88.1, 80.4, 47.0, 24.3, 17.1, 16.7, 16.4]) / acc_woNoise * 100;

subfig = subplot(1, 3, 2);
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

% xlabel('Avg. $$||\mathcal{A}||_F/||\mathcal{H}||_F$$ (dB)', 'Interpreter', 'latex');
xlabel('PSR (dB)', 'Interpreter', 'latex', 'FontSize', 14);

yticks([0 20 40 60 80 100]);
set(gca,'GridColor', 'k', ...
    'GridAlpha', .5);
set(gca,'yticklabels',[]);
fontsize(24, "points")


% subfig = subplot(1, 3, 2);
% title('JAR (1\times3 SIMO)', 'FontSize', 24);
% subfig.Position(2) = subfig.Position(2) + 0.12;
% subfig.Position(4) = subfig.Position(4) - 0.16;