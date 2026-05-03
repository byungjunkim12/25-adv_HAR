figure_save_path = '/Users/byungjun/Library/CloudStorage/GoogleDrive-byk004@ucsd.edu/My Drive/05 Publication/26-MOBICOM-HAR_attack/figure/';
figure_file_name = 'thr_TAR.pdf';

% Data
thr_GAIL     = [7.08, 23.69];
thr_CW       = [4.87, 21.22];
thr_blackFGM = [0.0, 15.15];
thr_univFGM  = [0.0, 13.25];
thr_BC       = [5.43, 13.85];
ampAcc = [thr_GAIL; thr_CW; thr_blackFGM; thr_univFGM; thr_BC]';  % [2 x 4]

patterns = {'single','cross','cross','single', 'single'};     % per series
angles   = [0, 45, 0, -45, 45];
labels   = {'GRAW','C&W', 'Black-box FGM', 'Universal FGM','Behavioral cloning'};

fig = figure; theme(fig,"light");
ax1  = subplot(1,2,1); hold(ax1, 'on'); 
set(fig, 'Position', [640,800,1500,400]);
barAcc = bar(ampAcc);             % returns 4 Bar objects for 4 series
cm = colororder(ax1);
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


xlabel(ax1,'SNR (dB)');
xticklabels(ax1,{'','','5','','','','','20'});
xtickangle(ax1,0);
ylabel('Throughput (MHz)');
% ylim([-7 7]);
title(ax1,'TAR (1\times3 SIMO, 5 GHz)','FontSize',24);

set(gca, 'FontSize', 24, ...
    'GridColor', 'k', 'GridAlpha', 0.5, ...
    'MinorGridColor', 'k', 'MinorGridAlpha', 0.3);
set(gca, 'XMinorTick','on', 'XMinorGrid','on', 'YMinorTick','on', 'YMinorGrid','on');

% ax1.Position(4) = ax1.Position(4) - 0.16;
% ax1.Position(2) = ax1.Position(2) + 0.16;
exportgraphics(fig, [figure_save_path, figure_file_name], 'ContentType', 'vector');
