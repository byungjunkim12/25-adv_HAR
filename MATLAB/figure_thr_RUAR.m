figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'throughput.pdf';

% Data
PSR_GAIL     = [17.29, 50.62];
PSR_CW       = [12.27, 48.52];
PSR_blackFGM = [20.97, 81.10];
PSR_univFGM  = [20.76, 79.95];
PSR_BC       = [14.38, 36.56];
ampAcc = [PSR_GAIL; PSR_CW; PSR_blackFGM; PSR_univFGM; PSR_BC]';  % [2 x 4]

patterns = {'single','cross','cross','single', 'single'};     % per series
angles   = [0, 45, 0, -45, 45];
labels   = {'GRAW','C&W', 'Black-box FGM', 'Universal FGM','Behavioral cloning'};

% fig = figure; theme(fig,"light");
ax2  = subplot(1,2,2); hold(ax2, 'on'); 

barAcc = bar(ampAcc);             % returns 4 Bar objects for 4 series
cm = colororder(ax2);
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
[legend_h, object_h, plot_h, text_str] =...
    legendflex(barAcc, labels, 'Padding', [2, 2, 10], 'FontSize', 18, 'Location', 'south');

legPatches = findobj(object_h, 'Type','patch');

% Set the two patches within the legend
for k = 1:numel(barAcc)
    legPatches(k).FaceColor = cm(k,:);
    hatchfill2(object_h(k+numel(barAcc)),...
        patterns{k}, 'HatchAngle', angles(k), 'HatchDensity', 50/4, 'HatchColor', 'k');
end

xlabel(ax2,'SNR (dB)');
xticklabels(ax2,{'','','5','','','','','20'});
xtickangle(ax2,0);
% ylabel(ax,'PSR (dB)');
% ylim([-7 7]);
title(ax2,'RUAR (2\times2 MIMO, 2.4 GHz)','FontSize',24);

set(gca, 'FontSize', 24, ...
    'GridColor', 'k', 'GridAlpha', 0.5, ...
    'MinorGridColor', 'k', 'MinorGridAlpha', 0.3, ...
    'YTickLabel', []);   
set(gca, 'XMinorTick','on', 'XMinorGrid','on', 'YMinorTick','on', 'YMinorGrid','on');

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');

% ax2.Position(4) = ax2.Position(4) - 0.16;
% ax2.Position(2) = ax2.Position(2) + 0.16;
ax2.Position(1) = ax2.Position(1) - 0.08;
