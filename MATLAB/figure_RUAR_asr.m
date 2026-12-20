close all;
RUAR_real_data;
figure_file_name = 'fig12_ASR_demo.pdf';

fig = figure; theme(fig, "light");
set(gcf, 'Position', [640, 320, 1000, 340]);

axA = axes(fig, 'Position', [0.145, 0.265, 0.715, 0.585]);
bar(axA, xPos, ASR_GRAW_real, 0.5, 'FaceColor', [0.2 0.8 0.2]); hold(axA, 'on');
plot(axA, xPos, ASR_GRAW, 'LineWidth', 2, 'Marker', 'o', 'MarkerSize', 10, ...
     'Color', [0.2 0.2 0.2]);
yline(axA, ASR_random_real, '--', 'LineWidth', 2.5, ...
      'Color', [0.45 0.45 0.45], 'HandleVisibility', 'off');

axA.XLim = xLimNew;  axA.XTick = xPos;  axA.XTickLabel = xLabels;
axA.YLim = [0, 100.1];  axA.YTick = [0, 25, 50, 75, 100];
axA.Color = 'none';  axA.Box = 'off';  axA.FontSize = 22;
axA.GridColor = 'k';  axA.GridAlpha = 0.5;  axA.GridLineWidth = 1.0;
grid(axA, 'on');
axA.Toolbar = [];

ylabel(axA, 'ASR (%)', 'FontSize', 24);
xlabel(axA, 'PSR (dB)', 'FontSize', 24);
title(axA, 'RUAR (2\times2 MIMO, 2.4 GHz)', 'FontSize', 22);
legend(axA, {'Real-time Demo', 'Offline processing'}, ...
       'FontSize', 20, 'Location', 'northwest');

set(fig, 'Units', 'inches');
fpos = get(fig, 'Position');
set(fig, 'PaperUnits', 'inches', 'PaperSize', [fpos(3) fpos(4)], ...
         'PaperPosition', [0 0 fpos(3) fpos(4)]);
print(fig, fullfile(figure_save_path, figure_file_name), '-dpdf', '-vector');

