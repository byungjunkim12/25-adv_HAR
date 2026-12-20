close all;
RUAR_real_data;
figure_file_name = 'fig12_link_quality.pdf';

%% ── Panel geometry (2 stacked panels) ────────────────────
L = 0.145;  W = 0.715;  H = 0.295;  G = 0.075;
posBot = [L, 0.265,     W, H];   % spatial diversity
posTop = [L, 0.265+H+G, W, H];   % spatial multiplexing

fig = figure; theme(fig, "light");
set(gcf, 'Position', [640, 190, 1000, 580]);

M = struct( ...
    'name',   {'Spatial multiplexing',  'Spatial diversity'}, ...
    'pos',    {posTop,                  posBot}, ...
    'PSRon',  {PSR_mux_on,              PSR_div_on}, ...
    'PSRoff', {PSR_mux_off,             PSR_div_off}, ...
    'BERon',  {BER_mux_on,              BER_div_on}, ...
    'BERoff', {BER_mux_off,             BER_div_off}, ...
    'showX',  {false,                   true});

for m = 1:numel(M)
    pos = M(m).pos;

    % --- BER axis (right, log) ---
    axBER = axes(fig, 'Position', pos);
    hOn  = plot(axBER, xPos, M(m).BERon,  '-',  'LineWidth', 2.4, ...
                'Marker', 'o', 'MarkerSize', 8, 'Color', cON_line, ...
                'MarkerFaceColor', 'w', 'MarkerEdgeColor', cON_line);  hold(axBER, 'on');
    hOff = plot(axBER, xPos, M(m).BERoff, '--', 'LineWidth', 2.4, ...
                'Marker', 's', 'MarkerSize', 8, 'Color', cOFF_line, ...
                'MarkerFaceColor', 'w', 'MarkerEdgeColor', cOFF_line);
    axBER.YScale = 'log';
    axBER.YLim   = [1e-5, 1.0];
    axBER.YTick  = [1e-5, 1e-3, 1e-1];
    axBER.XLim   = xLimNew;  axBER.XTick = xPos;
    if M(m).showX
        axBER.XTickLabel = xLabels;
        xlabel(axBER, 'PSR (dB)', 'FontSize', 26);
    else
        axBER.XTickLabel = repmat({''}, 1, numel(xPos));
    end
    axBER.YAxisLocation = 'right';
    axBER.Color = 'none';  axBER.Box = 'off';  axBER.FontSize = 22;
    axBER.GridColor = 'k';  axBER.GridAlpha = 0.5;  axBER.GridLineWidth = 1.0;
    grid(axBER, 'on');
    axBER.Toolbar = [];
    ylabel(axBER, 'BER', 'FontSize', 24);
    title(axBER, M(m).name, 'FontSize', 24, 'FontWeight', 'normal');

    % --- packet success axis (left, bars) ---
    axPSR = axes(fig, 'Position', pos);
    b = bar(axPSR, xPos, [M(m).PSRon(:), M(m).PSRoff(:)], 0.8);
    b(1).FaceColor = cON_bar;   b(1).EdgeColor = 'none';
    b(2).FaceColor = cOFF_bar;  b(2).EdgeColor = 'none';
    axPSR.YAxisLocation = 'left';
    axPSR.YLim = [0, 1];  axPSR.YTick = [0, 0.5, 1.0];
    axPSR.XLim = xLimNew;  axPSR.XTick = [];
    axPSR.Color = 'none';  axPSR.Box = 'off';  axPSR.FontSize = 22;
    axPSR.Toolbar = [];
    ylabel(axPSR, {'Packet', 'success rate'}, 'FontSize', 24);

    uistack(axPSR, 'bottom');
    uistack(axBER, 'top');

    % transparent text layer above both axes
    axTxt = axes(fig, 'Position', pos);
    axTxt.XLim = xLimNew;  axTxt.YLim = [0, 1];
    axTxt.Color = 'none';  axTxt.Visible = 'off';  axTxt.Toolbar = [];

    markLabels = xLabels;
    for t = 1:numel(markLabels)
        iMark = find(strcmp(xLabels, markLabels{t}), 1);
        for sIdx = 1:2
            xv = b(sIdx).XEndPoints(iMark);
            yv = b(sIdx).YEndPoints(iMark);
            if yv > 0.40          % tall bar: label inside, below the top
                ya = yv - 0.03;  ha = 'right';
            else                  % short bar: label above the top
                ya = yv + 0.03;  ha = 'left';
            end
            text(axTxt, xv, ya, sprintf('%.1f%%', yv * 100), ...
                'Rotation', 90, 'HorizontalAlignment', ha, ...
                'VerticalAlignment', 'middle', 'FontSize', 12, ...
                'FontWeight', 'bold', 'Color', 'k');
        end
    end
    uistack(axTxt, 'top');

    if m == 1
        pxOn  = patch(axBER, 'XData', NaN, 'YData', NaN, ...
                      'FaceColor', cON_bar,  'EdgeColor', 'none');
        pxOff = patch(axBER, 'XData', NaN, 'YData', NaN, ...
                      'FaceColor', cOFF_bar, 'EdgeColor', 'none');
        lg = legend(axBER, [pxOn, pxOff, hOn, hOff], ...
            {'Packet success rate (w/ payload comp.)', 'Packet success rate (w/o payload comp.)', ...
             'BER (w/ payload comp.)',     'BER (w/o payload comp.)'}, ...
            'FontSize', 20, 'NumColumns', 2);
        lg.ItemTokenSize = [32 18];
    end

    axBER.Position = pos;
    axPSR.Position = pos;
    axTxt.Position = pos;
end

% place the shared legend below both panels
lg.Units = 'normalized';
lgp = lg.Position;
lg.Position = [L + W/2 - lgp(3)/2, 0.020, lgp(3), lgp(4)];
lg.Box = 'off';

set(fig, 'Units', 'inches');
fpos = get(fig, 'Position');
set(fig, 'PaperUnits', 'inches', 'PaperSize', [fpos(3) fpos(4)], ...
         'PaperPosition', [0 0 fpos(3) fpos(4)]);
print(fig, fullfile(figure_save_path, figure_file_name), '-dpdf', '-vector');

