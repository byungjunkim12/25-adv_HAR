figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'targetAcc.pdf';

% Data
PSR_GAIL     = [-4.56, -2.22];
PSR_CW       = [-3.01, 7.78];
PSR_blackFGM = [-4.78, -2.59];
PSR_univFGM  = [-6.05, -0.5];
PSR_BC       = [-0.97, 3.01];
ampAcc = [PSR_GAIL; PSR_CW; PSR_blackFGM; PSR_univFGM; PSR_BC]';  % [2 x 4]

patterns = {'single','cross','cross','single', 'single'};     % per series
angles   = [0, 45, 0, -45, 45];
labels   = {'GRAW','C&W', 'Black-box FGM', 'Universal FGM','Behavioral cloning'};

% fig = figure; theme(fig,"light");
ax  = subplot(1,2,2); hold(ax, 'on'); 

barAcc = bar(ampAcc);             % returns 4 Bar objects for 4 series
cm = colororder(ax);
for k = 1:numel(barAcc)
    barAcc(k).FaceColor = cm(k,:);
    barAcc(k).EdgeColor = 'k';
end
% [.9 .9 .9]

for k = 1:numel(barAcc)
    hatchfill2(barAcc(k), patterns{k}, 'HatchAngle', angles(k),...
        'HatchDensity', 60, 'HatchColor', 'black', 'HatchLineWidth', 1);
    % hatchfill2(bar2(:), 'single', 'HatchAngle', 45, 'HatchDensity', 40, 'HatchColor', 'black');
end
% Draw the legend
% ,'Universal FGM','Behavioral cloning'
[legend_h, object_h, plot_h, text_str] =...
    legendflex(barAcc, labels, 'Padding', [2, 2, 10], 'FontSize', 18,...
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

xlabel(ax,'ASR');
xticklabels(ax,{'','','50%','','','','','75%'});
% xticklabels(ax,{'','','','','','','',''});
xtickangle(ax,0);
% ylabel(ax,'PSR (dB)','Interpreter','latex');
ylim([-5 10]);
title(ax,'Train: NLOS$\rightarrow$Test: LOS','Interpreter','latex','FontSize',24);

set(gca, 'FontSize', 24);
set(gca, 'XMinorTick','on', 'XMinorGrid','on', 'YMinorTick','on', 'YMinorGrid','on');
set(gca,'yticklabels',[]);

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');

% ax.Position(4) = ax.Position(4) - 0.16;
% ax.Position(2) = ax.Position(2) + 0.13;
% ax.Position(1) = ax.Position(1) - 0.10;
