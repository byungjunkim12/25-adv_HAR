% err_bits_plot = err_bits_coded_valid_cumul;
bin_edges = [0, 0.5, 1.0:1.0:30];

fig = figure; theme(fig, "light");
set(gcf, 'Position', [640, 200, 900, 330]);

ccdfplot = @(x, varargin) plot(sort(x), max(1 - (1:numel(x))'/numel(x), 1e-4), varargin{:});

n_zero = sum(err_bits_uncoded_valid_cumul_m4 == 0);
n_total = numel(err_bits_uncoded_valid_cumul_m4);
h1_main = ccdfplot(err_bits_uncoded_valid_cumul_m4); h1_main.LineWidth = 4; h1_main.Color = [0 0.4470 0.7410];
hold on;
grid on;

n_zero = sum(err_bits_uncoded_valid_cumul_m3 == 0);
n_total = numel(err_bits_uncoded_valid_cumul_m3);
h2_main = ccdfplot(err_bits_uncoded_valid_cumul_m3, 'LineStyle', '--'); h2_main.LineWidth = 4;
hold on;
grid on;

n_zero = sum(err_bits_uncoded_valid_cumul_m2 == 0);
n_total = numel(err_bits_uncoded_valid_cumul_m2);
h3_main = ccdfplot(err_bits_uncoded_valid_cumul_m2, 'LineStyle', ':'); h3_main.LineWidth = 4;

set(gca, 'YScale', 'log')

set(gca, 'GridColor', 'k', 'GridAlpha', 0.5)
grid on;
xlabel('No. of error bits', 'FontSize', 24)
ylabel('CCDF', 'FontSize', 24);
xlim([-50, 4000]);
% ylim([0.01, 1.0]);
fontsize(24, "points")

ax = gca;
ax.GridLineWidth = 1.0;
ax.YTick = [1e-4, 1e-3, 1e-2, 1e-1, 1e0];
ylim([1e-4, 1.0]);

ax_main = gca;
% legend(ax_main, [h1_main, h2_main, h3_main], {'PSR = -4dB', 'PSR = -3dB', 'PSR = -2dB'}, 'FontSize', 20, 'NumColumns', 3);

r = rectangle('Position', [-80 1e-2 200 .5], 'EdgeColor', 'red', 'LineWidth', 2.0);
r.Clipping = 'off';

ax_inset = axes('Position', [0.30 0.40 0.20 0.25]);
h1 = ccdfplot(err_bits_uncoded_valid_cumul_m4); hold on;
h2 = ccdfplot(err_bits_uncoded_valid_cumul_m3, 'LineStyle', '--');
h3 = ccdfplot(err_bits_uncoded_valid_cumul_m2, 'LineStyle', ':');

h1.LineWidth = 4;
h2.LineWidth = 4;
h3.LineWidth = 4;

set(ax_inset, 'YScale', 'log');

set(ax_inset, 'XTickLabelRotation', 0);
ax_inset.LooseInset(2) = 0;
ax_inset.Position = [0.30 0.37 0.20 0.22];

set(ax_inset, 'Color', 'w');
ax_inset.Box = 'on';
ax_inset.XColor = 'k';
ax_inset.YColor = 'k';
ax_inset.GridColor = 'k';
ax_inset.GridAlpha = 0.2;
ax_inset.GridLineWidth = 1.0;
grid(ax_inset, 'on'); 

ti = ax_inset.TightInset;
pos = ax_inset.Position;
extra_left = 0.035;
extra_bottom = 0.065;
outerpos = [pos(1)-ti(1)-extra_left, pos(2)-ti(2)-extra_bottom, ...
            pos(3)+ti(1)+ti(3)+extra_left, pos(4)+ti(2)+ti(4)+extra_bottom];

ax_bg = axes('Position', outerpos, 'Color', 'white');
ax_bg.XTick = []; ax_bg.YTick = []; ax_bg.Box = 'off';

ax_border = axes('Position', outerpos, 'Color', 'none');
ax_border.XTick = [];
ax_border.YTick = [];
ax_border.Box = 'on';
ax_border.LineWidth = 2.0;
ax_border.XColor = 'red';
ax_border.YColor = 'red';

uistack(ax_bg, 'bottom');
uistack(ax_inset, 'top');
uistack(ax_border, 'top');

xlim(ax_inset, [-5 50]);
ylim(ax_inset, [1e-2 .5]);
set(ax_inset, 'FontSize', 17);

axes(ax_main);
hl2 = plot([-80 520], [1e-2 1.0e-4], 'Color', [0.6 0.6 0.6], 'LineWidth', 1.5);
hl2.Clipping = 'off';

hl3 = plot([120 1930], [.5 1.4e-2], 'Color', [0.6 0.6 0.6], 'LineWidth', 1.5);

hl2.Annotation.LegendInformation.IconDisplayStyle = 'off';
hl3.Annotation.LegendInformation.IconDisplayStyle = 'off';

uistack(hl2, 'bottom');
uistack(hl3, 'bottom');

uistack(ax_bg, 'bottom');
uistack(ax_main, 'bottom');
uistack(ax_bg, 'top');
uistack(ax_inset, 'top');
uistack(ax_border, 'top');

lg = legend(ax_main, [h1_main, h2_main, h3_main], ...
    {'PSR = -4dB', 'PSR = -3dB', 'PSR = -2dB'}, ...
    'FontSize', 20, 'NumColumns', 3);
lg.ItemTokenSize = [40, 18];

drawnow;
allobj = findall(lg);
for i = 1:numel(allobj)
    if isprop(allobj(i), 'LineWidth')
        allobj(i).LineWidth = 1;
    end
end
drawnow;

uistack(lg, 'top');


figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'cdf_BER.pdf';

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');