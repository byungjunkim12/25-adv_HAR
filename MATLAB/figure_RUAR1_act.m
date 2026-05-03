figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';

% Data
acc_woAtt     = [60, 63, 60, 60, 67] * 1.44;
acc_GAIL     = [10, 10, 3, 57, 13] * 1.5;
acc_CW       = [0, 23, 17, 65, 27] * 1.5;
acc_BC       = [43, 23, 0, 65, 0] * 1.5;
ampAcc = [acc_woAtt; acc_GAIL; acc_CW; acc_BC]';  % [2 x 6]

patterns = {'fill','single','cross','single','single', 'cross', 'single'};     % per series
angles   = [0, 0, 45, 45, -45, 0, 90];
labels   = {'Without attack', 'GRAW','C&W', 'Behavioral cloning'};

% fig = figure; theme(fig,"light");
% set(fig, 'Position', [640,800,1500,300]);
ax  = subplot(1,2,2); hold(ax, 'on'); 

barAcc = bar(ampAcc);             % returns 4 Bar objects for 4 series
cm = colororder(ax);

cm(4, :) = cm(5,:);
cm(3, :) = cm(2,:);
cm(2, :) = cm(1,:);
cm(1, :) = cm(6,:);
for k = 1:numel(barAcc)
    barAcc(k).FaceColor = cm(k,:);
    barAcc(k).EdgeColor = 'k';
end
% [.9 .9 .9]

for k = 1:numel(barAcc)
    hatchfill2(barAcc(k), patterns{k}, 'HatchAngle', angles(k),...
        'HatchDensity', 40, 'HatchColor', 'black', 'HatchLineWidth', 1);
    % hatchfill2(bar2(:), 'single', 'HatchAngle', 45, 'HatchDensity', 40, 'HatchColor', 'black');
end

% Draw the legend
% ,'Universal FGM','Behavioral cloning'
[legend_h, object_h, plot_h, text_str] =...
    legendflex(barAcc, labels, 'Padding', [2, 2, 10], 'FontSize', 17,...
    'ref', gca, ...
    'ncol', 1);
% 

legPatches = findobj(object_h, 'Type','patch');
% set(legPatches, 'FaceAlpha', 0.2);

% Set the two patches within the legend
for k = 1:numel(barAcc)
    legPatches(k).FaceColor = cm(k,:);
    hatchfill2(object_h(k+numel(barAcc)),...
        patterns{k}, 'HatchAngle', angles(k), 'HatchDensity', 50/4, 'HatchColor', 'k');
end


xlabel(ax,'Activity');
xticklabels(ax,{"""walk""",'',"""run""",'',"""sit/stand""",'',"""turn""",'',"""still"""});
xtickangle(ax,0);
% ylim([-7 7]);
title(ax,'RUAR (2\times2 MIMO, 2.4 GHz), Model E (CNN)','FontSize',20);
set(gca, 'FontSize', 20, ...
    'GridColor', 'k', ...
    'GridAlpha', 0.5, ...
    'MinorGridColor', 'k', ...
    'MinorGridAlpha', 0.3);
set(gca, 'XMinorTick','on', 'XMinorGrid','on', 'YMinorTick','on', 'YMinorGrid','on', ...
    'YTickLabel', []);
grid on;
% set(fig, 'Position', [640,800,1240,450]);
% set(object_h, 'Location', south)

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');

ax.Position(4) = ax.Position(4) - 0.16;
ax.Position(2) = ax.Position(2) + 0.13;
ax.Position(1) = ax.Position(1) - 0.1;
