figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'targetAcc.pdf';

% Data
PSR_GAIL     = [-4.28, 1.10];
PSR_CW       = [-4.79, 6.99];
PSR_blackFGM = [-4.22, 2.53];
PSR_univFGM  = [-3.54, 6.69];
PSR_BC       = [-1.38, 1.91];
ampAcc = [PSR_GAIL; PSR_CW; PSR_blackFGM; PSR_univFGM; PSR_BC]';  % [2 x 4]

patterns = {'single','cross','cross','single', 'single'};     % per series
angles   = [0, 45, 0, -45, 45];
labels   = {'GRAW','C&W', 'Black-box FGM', 'Universal FGM','Behavioral cloning'};

fig = figure; theme(fig,"light");
ax  = subplot(1,2,1); hold(ax, 'on'); 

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
% [legend_h, object_h, plot_h, text_str] =...
%     legendflex(barAcc, labels, 'Padding', [2, 2, 10], 'FontSize', 18, 'Location', 'south');

% legPatches = findobj(object_h, 'Type','patch');

% Set the two patches within the legend
% for k = 1:numel(barAcc)
%     legPatches(k).FaceColor = cm(k,:);
%     hatchfill2(object_h(k+numel(barAcc)),...
%         patterns{k}, 'HatchAngle', angles(k), 'HatchDensity', 70/4, 'HatchColor', 'k');
% end

xlabel(ax,'ASR');
xticklabels(ax,{'','','50%','','','','','80%'});
xtickangle(ax,0);
ylabel(ax,'PSR (dB)','Interpreter','latex');
ylim([-5 10]);
title(ax,'Train: LOS$\rightarrow$Test: NLOS','Interpreter','latex','FontSize',24);

set(gca, 'FontSize', 24);
set(gca, 'XMinorTick','on', 'XMinorGrid','on', 'YMinorTick','on', 'YMinorGrid','on');
grid on;

set(fig, 'Position', [640,800,1500,450]);


exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');

% ax  = subplot(1,2,1); 
% ax.Position(4) = ax.Position(4) - 0.16;
% ax.Position(2) = ax.Position(2) + 0.13;