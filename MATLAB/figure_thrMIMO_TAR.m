figure_save_path = '/Users/byungjun/Google Drive/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'throughput_MIMO.pdf';

% Data
thr_GRAW = [9.60, 25.47, 37.26, 46.14];
thr_CW   = [20.22, 28.55, 29.71, 31.30];
thr_BC   = [17.24, 36.56, 49.45, 58.08];
thr_woNoise = 65;
ampAcc = [thr_GRAW; thr_CW; thr_BC]';  % [2 x 4]

patterns = {'single','cross','single'};     % per series
angles   = [0, 45, 45];
labels   = {'GRAW','C&W', 'Black-box FGM'};

fig = figure; theme(fig,"light");
set(fig, 'Position', [640,800,1240,450]);
ax  = subplot(1,2,1); hold(ax, 'on'); 

barAcc = bar(ampAcc);             % returns 4 Bar objects for 4 series
cm = colororder(ax);
for k = 1:numel(barAcc)
    barAcc(k).FaceColor = cm(k,:);
    barAcc(k).EdgeColor = 'k';
end
% [.9 .9 .9]
yline(thr_woNoise, '--', 'LineWidth', 6); 

for k = 1:numel(barAcc)
    hatchfill2(barAcc(k), patterns{k}, 'HatchAngle', angles(k),...
        'HatchDensity', 60, 'HatchColor', 'black', 'HatchLineWidth', 1);
    % hatchfill2(bar2(:), 'single', 'HatchAngle', 45, 'HatchDensity', 40, 'HatchColor', 'black');
end

% Draw the legend
[legend_h, object_h, plot_h, text_str] =...
    legendflex(barAcc, labels, 'Padding', [2, 2, 10], 'FontSize', 18, 'Location', 'south');

legPatches = findobj(object_h, 'Type','patch');

% Set the two patches within the legend
for k = 1:numel(barAcc)
    legPatches(k).FaceColor = cm(k,:);
    hatchfill2(object_h(k+numel(barAcc)),...
        patterns{k}, 'HatchAngle', angles(k), 'HatchDensity', 70/4, 'HatchColor', 'k');
end

xlabel(ax,'Target classifier accuracy');
xticklabels(ax,{'1\times1','','2\times2','','3\times3','','4\times4',''});
ax.TickLabelInterpreter = 'latex';
xtickangle(ax,0);
ylabel(ax,'PSR (dB)','Interpreter','latex');
% ylim([-7 7]);
title(ax,'TAR','FontSize',24);

set(gca, 'FontSize', 24);
set(gca, 'XMinorTick','on', 'XMinorGrid','on', 'YMinorTick','on', 'YMinorGrid','on');

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');

% ax.Position(4) = ax.Position(4) - 0.16;
% ax.Position(2) = ax.Position(2) + 0.13;
% ax.Position(1) = ax.Position(1) + 0.01;