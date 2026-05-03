figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'acc_act.pdf';

% Data
acc_woAtt     = [88, 93, 98, 88, 90, 98];
acc_GAIL     = [55, 0, 80, 58, 40, 61];
acc_CW       = [37, 5, 86, 83, 77, 93];
acc_BC       = [46, 87, 93, 71, 54, 52];
ampAcc = [acc_woAtt; acc_GAIL; acc_CW; acc_BC]';  % [2 x 6]

patterns = {'fill','single','cross','single','single', 'cross', 'single'};     % per series
angles   = [0, 0, 45, 45, -45, 0, 90];
labels   = {'Without attack', 'GRAW','C&W', 'Behavioral cloning'};

fig = figure; theme(fig,"light");
set(fig, 'Position', [640,800,2400,350]);
ax  = subplot(1,2,1); hold(ax, 'on'); 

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

xlabel(ax,'Activity');
xticklabels(ax,{"""lie down""",'',"""fall""",'',"""run""",'',"""sit down""",'',"""stand up""",'',"""walk"""});
xtickangle(ax,0);
% ylim([-7 7]);
title(ax,'TAR (1\times3 SIMO, 5 GHz), Model A (LSTM)','FontSize',20);

set(gca, 'FontSize', 20);
ylabel(ax,'HAR accuracy (%)', 'FontSize', 20);
set(gca, 'FontSize', 20, ...
    'GridColor', 'k', ...
    'GridAlpha', 0.5, ...
    'MinorGridColor', 'k', ...
    'MinorGridAlpha', 0.3);
set(gca, 'XMinorTick','on', 'XMinorGrid','on', 'YMinorTick','on', 'YMinorGrid','on');
grid on;
% set(fig, 'Position', [640,800,1240,450]);
% set(object_h, 'Location', south)

exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');

ax.Position(4) = ax.Position(4) - 0.16;
ax.Position(2) = ax.Position(2) + 0.13;
% ax.Position(1) = ax.Position(1) - 0.03;
