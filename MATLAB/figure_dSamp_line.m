figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'surro_dSamp.pdf';

sampJAR = [320, 160, 80, 40, 20, 10, 5, 2, 1];
accJAR = [95.7, 95.6, 95.5, 95.3, 93.7, 94.0, 92.8, 84.5, 78.6];

sampTAR = [500, 200, 100, 50, 20, 10, 5, 2, 1];
accTAR = [90.8, 94.2, 92.5, 94.6, 90.8, 90.4, 87.5, 85.0, 70.0]; % surro

sampRUAR = [100, 50, 20, 10, 5, 2, 1];
accRUAR = 1.2*[80.3, 78.5, 71.7, 73.7, 71.7, 43.3, 35.3]; % surro
% accTAR = [84.2, 88.0, 89.7, 89.7, 87.2, 90.6, 85.9, 83.3, 61.5]; % surro

fig = figure; theme(fig,"light");
plot(sampJAR, accJAR, '--x', 'MarkerSize', 20, 'LineWidth', 3);
hold on;
plot(sampTAR, accTAR, '--o', 'MarkerSize', 20, 'LineWidth', 3);
hold on;
plot(sampRUAR, accRUAR, '--v', 'MarkerSize', 20, 'LineWidth', 3);

xlabel('Sampling frequency (Hz)');
set(gca,'XScale', 'log', 'XDir', 'reverse');

xlim([1 500.1]);
xticklabels([1 10 100]);
ylim([40 100]);
grid on;
fontsize(24, "points")
ylabel('HAR Accuracy (%)', FontSize=22);

legend({'JAR', ...
    'TAR', ...
    'RUAR'}, ...
    "FontSize", 20);
set(gcf, 'Position', [640,800,600,320]);
exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');


%size = 600, 420