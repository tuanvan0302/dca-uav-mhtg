function render_demo(names, tStill, tdir)
% RENDER_DEMO  Render comparison videos from simulation traces
% (data/traces/<scene>.mat written by scripts/export_traces.py).
%
%   render_demo                             % every trace in data/traces -> reports/videos/*.mp4
%   render_demo({'mixed_hard_0001003'})     % one scene
%   render_demo({'mixed_hard_0001003'}, 6)  % one still frame at t = 6 s -> reports/figures/*_t6.0.png
%   render_demo(names, [], folder)          % traces from another folder
%
% Each video: one 3D tile per method (same scene, same seed, run side by side on the
% simulation clock) plus one tile with the true clearance over time.
% Legend: solid line = flown path; dashed = DCA plan being tracked; purple dots =
% coarse world-model path (CEM); faint ring around an obstacle = 0.5 m safety margin;
% orange rotors = CBF is modifying the command; red = collision; blue wireframe =
% hidden obstacle kept in memory, drawn at its predicted position.
here = fileparts(mfilename('fullpath'));
root = fileparts(here);
if nargin < 2, tStill = []; end
if nargin < 3 || isempty(tdir), tdir = fullfile(root, 'data', 'traces'); end
if nargin < 1 || isempty(names)
    d = dir(fullfile(tdir, '*.mat'));
    names = erase({d.name}, '.mat');
end
if isempty(tStill)
    outdir = fullfile(root, 'reports', 'videos'); ext = '.mp4';
else
    outdir = fullfile(root, 'reports', 'figures'); ext = sprintf('_t%.1f.png', tStill);
end
if ~exist(outdir, 'dir'), mkdir(outdir); end
for k = 1:numel(names)
    render_one(fullfile(tdir, [names{k} '.mat']), fullfile(outdir, [names{k} ext]), tStill);
end
end

% -------------------------------------------------------------------------
function render_one(src, dst, tStill)
S = load(src);
zcl = inf; if isfield(S, 'z_ceil') && ~isnan(double(S.z_ceil)), zcl = double(S.z_ceil); end
runs = S.runs; if ~iscell(runs), runs = num2cell(runs); end
nR = numel(runs);
FPS = 20; DT = 0.25; HOLD = 2.0;
% one colour per method
CFG_COL = containers.Map( ...
    {'dca', 'wm_cem', 'dca_wm_pred', 'dca_wm', 'dca_ideal', 'dca_cbf', 'dca_wm_cbf', 'dca_ideal_cbf', ...
     'dca_wm_cbf_nomem', 'dca_wm_cbf_cvmem'}, ...
    {[0.12 0.47 0.71], [0.58 0.40 0.74], [0.10 0.70 0.80], [0.17 0.63 0.17], [0.35 0.35 0.35], ...
     [0.89 0.47 0.76], [0.85 0.37 0.01], [0.10 0.10 0.10], [0.70 0.60 0.10], [0.50 0.50 0.50]});
% obstacle colour by kind: static, constant velocity, patrol, cooperative, territorial, pillar
KIND_COL = [0.55 0.55 0.58; 0.45 0.50 0.58; 0.25 0.45 0.85; 0.20 0.65 0.55; 0.95 0.55 0.10; 0.55 0.45 0.35];

% video length: until every method has finished (capped at 60 s)
tEnd = 0;
for i = 1:nR, tEnd = max(tEnd, double(runs{i}.flight)); end
tEnd = min(tEnd + 1.0, 60);
OC = cell(nR, 1); OR = cell(nR, 1);
for i = 1:nR
    OC{i} = double(runs{i}.obs_c); OR{i} = double(runs{i}.obs_r);
    if ndims(OC{i}) == 2, OC{i} = reshape(OC{i}, size(OC{i}, 1), 1, 3); end
    if isvector(OR{i}) && size(OC{i}, 2) == 1, OR{i} = OR{i}(:); end
end
M = size(OC{1}, 2);
okind = zeros(M, 1); if isfield(S, 'obs_kind'), okind = double(S.obs_kind(:)); end
overt = false(M, 1); if isfield(S, 'obs_vert'), overt = logical(S.obs_vert(:)); end

% scene box: from the goal and the obstacles
g0 = double(S.goal(:))';
XR = [-0.5, max(11.5, g0(1) + 1.5)];
yabs = 4.6;
for i = 1:nR, yabs = max(yabs, min(7.5, max(abs(reshape(OC{i}(:, :, 2), [], 1))) + 0.8)); end
YR = [-yabs, yabs];
zTop = 4;
for i = 1:nR, zTop = max(zTop, min(9, ceil(max(double(runs{i}.p(:, 3))) + 0.5))); end
if ~isinf(zcl), zTop = max(zTop, min(zcl + 0.5, 10.5)); end

fig = figure('Visible', 'off', 'Color', 'w', 'Units', 'pixels', 'Position', [0 0 1600 900], ...
             'PaperUnits', 'inches', 'PaperPositionMode', 'manual', 'PaperPosition', [0 0 16 9], ...
             'DefaultAxesFontName', 'Arial', 'DefaultTextFontName', 'Arial');
ncol = 2; if nR + 1 > 4, ncol = 3; end
if nR + 1 > 6, ncol = 4; end
tl = tiledlayout(fig, 2, ncol, 'TileSpacing', 'compact', 'Padding', 'compact');
tl.Units = 'normalized'; tl.OuterPosition = [0 0 1 0.91];
annotation(fig, 'textbox', [0 0.955 1 0.045], 'String', strtrim(char(S.title)), 'EdgeColor', 'none', ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'FontSize', 22, ...
    'FontWeight', 'bold', 'FontName', 'Arial');
annotation(fig, 'textbox', [0 0.915 1 0.04], 'String', strtrim(char(S.question)), 'EdgeColor', 'none', ...
    'HorizontalAlignment', 'center', 'VerticalAlignment', 'middle', 'FontSize', 15, ...
    'Color', [0.3 0.3 0.3], 'FontName', 'Arial');

[sx, sy, sz] = sphere(24); th = linspace(0, 2*pi, 64);
[cxx, cyy, czz] = cylinder(1, 24);
P = cell(nR, 1);
for i = 1:nR
    r = runs{i}; cfg = strtrim(char(r.cfg));
    col = [0.2 0.2 0.2]; if isKey(CFG_COL, cfg), col = CFG_COL(cfg); end
    ax = nexttile(tl); hold(ax, 'on'); P{i}.ax = ax;
    axis(ax, 'equal'); grid(ax, 'on'); box(ax, 'on');
    xlim(ax, XR); ylim(ax, YR); zlim(ax, [0 zTop]);
    view(ax, -28, 30); camlight(ax, 'headlight'); lighting(ax, 'gouraud');
    zlabel(ax, 'altitude (m)');
    set(ax, 'FontSize', 9, 'XColor', [.4 .4 .4], 'YColor', [.4 .4 .4], 'ZColor', [.4 .4 .4], ...
        'Box', 'off', 'Color', 'none');
    patch(ax, [XR(1) XR(2) XR(2) XR(1)], [YR(1) YR(1) YR(2) YR(2)], [0 0 0 0], [0.93 0.95 0.92], ...
          'EdgeColor', [0.7 0.7 0.7], 'FaceLighting', 'none');
    plot3(ax, g0(1), g0(2), g0(3), 'p', 'MarkerSize', 16, 'MarkerFaceColor', [0.2 0.75 0.3], ...
          'MarkerEdgeColor', 'k');
    plot3(ax, [g0(1) g0(1)], [g0(2) g0(2)], [0 g0(3)], '-', 'Color', [0.2 0.6 0.3]);
    if ~isinf(zcl) && zcl <= zTop
        patch(ax, [XR(1) XR(2) XR(2) XR(1)], [YR(1) YR(1) YR(2) YR(2)], zcl * [1 1 1 1], [0.3 0.5 0.9], ...
              'FaceAlpha', 0.08, 'EdgeColor', [0.3 0.5 0.9], 'LineStyle', '--', 'FaceLighting', 'none');
        text(ax, XR(1) + 0.3, YR(2) - 0.3, zcl + 0.15, sprintf('ceiling %.1f m', zcl), ...
             'Color', [0.2 0.4 0.8], 'FontSize', 9);
    end
    P{i}.obs = gobjects(M, 1); P{i}.ring = gobjects(M, 1); P{i}.surf = gobjects(M, 1);
    for m = 1:M
        P{i}.obs(m) = hgtransform(ax);
        kc = KIND_COL(min(okind(m), 5) + 1, :);
        if overt(m)            % pillar: from the ground above the ceiling
            P{i}.surf(m) = surf(ax, cxx, cyy, czz * zTop, 'Parent', P{i}.obs(m), 'FaceColor', kc, ...
                 'EdgeColor', 'none', 'FaceAlpha', 0.75, 'FaceLighting', 'gouraud');
        else
            P{i}.surf(m) = surf(ax, sx, sy, sz, 'Parent', P{i}.obs(m), 'FaceColor', kc, ...
                 'EdgeColor', 'none', 'FaceAlpha', 0.75, 'FaceLighting', 'gouraud');
        end
        P{i}.ring(m) = hgtransform(ax);
        plot3(ax, cos(th), sin(th), zeros(size(th)), '-', 'Parent', P{i}.ring(m), ...
              'Color', [0.85 0.3 0.3 0.45], 'LineWidth', 1);
    end
    % hidden obstacles kept in memory: wireframe sphere at the PREDICTED position
    P{i}.hasMem = isfield(r, 'mem') && any(double(r.mem(:)) > 0);
    P{i}.ghost = gobjects(M, 1);
    if P{i}.hasMem
        [gx, gy, gz] = sphere(12);
        for m = 1:M
            P{i}.ghost(m) = hgtransform(ax);
            mesh(ax, gx, gy, gz, 'Parent', P{i}.ghost(m), 'EdgeColor', [0.05 0.45 0.95], ...
                 'FaceColor', [0.05 0.45 0.95], 'FaceAlpha', 0.15, 'LineWidth', 1.6);
            text(ax, 0, 0, 1.9, 'memory', 'Parent', P{i}.ghost(m), 'Color', [0.05 0.40 0.90], ...
                 'FontSize', 10, 'FontWeight', 'bold', 'HorizontalAlignment', 'center');
            set(P{i}.ghost(m), 'Visible', 'off');
        end
    end
    P{i}.trail = plot3(ax, nan, nan, nan, '-', 'Color', col, 'LineWidth', 2.2);
    P{i}.shadow = plot3(ax, nan, nan, nan, '-', 'Color', [0.6 0.6 0.6], 'LineWidth', 1);
    P{i}.plan = plot3(ax, nan, nan, nan, '--', 'Color', col * 0.8, 'LineWidth', 1.2);
    P{i}.coarse = plot3(ax, nan, nan, nan, ':', 'Color', [0.55 0.25 0.75], 'LineWidth', 1.6);
    P{i}.coll = plot3(ax, nan, nan, nan, 'x', 'Color', [0.9 0 0], 'MarkerSize', 14, 'LineWidth', 3);
    % UAV: X frame + 4 rotors
    P{i}.uav = hgtransform(ax); a = 0.32; rr = 0.13;
    plot3(ax, [-a a nan -a a], [-a a nan a -a], [0 0 nan 0 0], 'k-', 'LineWidth', 2.5, 'Parent', P{i}.uav);
    P{i}.rot = gobjects(4, 1); cs = [a a; -a a; -a -a; a -a];
    for q = 1:4
        P{i}.rot(q) = patch(ax, cs(q,1) + rr*cos(th), cs(q,2) + rr*sin(th), 0*th, col, ...
                            'FaceAlpha', 0.85, 'EdgeColor', 'k', 'Parent', P{i}.uav);
    end
    % sensor footprint at UAV altitude: disc (sphere) or fan
    P{i}.sens = []; P{i}.slbl = ''; P{i}.isFan = false;
    if isfield(r, 'sense_lbl'), P{i}.slbl = strtrim(char(r.sense_lbl)); end
    if isfield(r, 'sense_R') && ~isnan(double(r.sense_R))
        Rs = double(r.sense_R); az = double(r.sense_az);
        if isnan(az)
            ang = linspace(-pi, pi, 72); vx = Rs * cos(ang); vy = Rs * sin(ang);
        else
            P{i}.isFan = true;
            ang = linspace(-az, az, 40) * pi / 180;
            vx = [0, Rs * cos(ang), 0]; vy = [0, Rs * sin(ang), 0];
        end
        P{i}.sens = hgtransform(ax);
        patch(ax, vx, vy, zeros(size(vx)), [1.0 0.85 0.2], 'FaceAlpha', 0.13, ...
              'EdgeColor', [0.85 0.6 0.0], 'LineWidth', 1.2, 'FaceLighting', 'none', 'Parent', P{i}.sens);
    end
    lbl = cfg; if isfield(r, 'label'), lbl = strtrim(char(r.label)); end
    if isempty(P{i}.slbl)
        title(ax, lbl, 'FontSize', 14, 'Color', col * 0.85);
    else
        title(ax, {lbl, ['sensor ' P{i}.slbl]}, 'FontSize', 13, 'Color', col * 0.85);
    end
    P{i}.txt = text(ax, 0.01, 0.99, '', 'Units', 'normalized', 'FontSize', 12, ...
                    'FontWeight', 'bold', 'VerticalAlignment', 'top', 'BackgroundColor', [1 1 1], 'Margin', 3);
    P{i}.col = col; P{i}.cfg = cfg; P{i}.lbl = lbl; P{i}.firstColl = nan;
end

% clearance tile
nTiles = 2 * ncol;
if nR + 1 < nTiles, axc = nexttile(tl, [1 nTiles - nR]); else, axc = nexttile(tl); end
hold(axc, 'on'); grid(axc, 'on'); box(axc, 'on');
cmax = 0;
for i = 1:nR, cmax = max(cmax, min(max(double(runs{i}.clear)), 3)); end
xlim(axc, [0 tEnd]); ylim(axc, [-1 max(2, cmax + 0.2)]);
patch(axc, [0 tEnd tEnd 0], [-1 -1 0 0], [1 0.85 0.85], 'EdgeColor', 'none');
patch(axc, [0 tEnd tEnd 0], [0 0 0.5 0.5], [1 0.95 0.85], 'EdgeColor', 'none');
text(axc, 0.3, -0.5, 'COLLISION', 'Color', [0.8 0 0], 'FontWeight', 'bold', 'FontSize', 11);
text(axc, 0.3, 0.25, 'below 0.5 m margin', 'Color', [0.7 0.4 0], 'FontSize', 10);
xlabel(axc, 'time (s)'); ylabel(axc, 'true clearance to the nearest obstacle (m)');
title(axc, 'Clearance over time', 'FontSize', 14);
hc = gobjects(nR, 1);
for i = 1:nR
    ls = '-';
    hc(i) = plot(axc, nan, nan, ls, 'Color', P{i}.col, 'LineWidth', 2, 'DisplayName', P{i}.lbl);
end
lg = legend(axc, hc, 'Location', 'northoutside', 'Orientation', 'horizontal', 'FontSize', 10, ...
            'Interpreter', 'none');
if nR > 3, lg.NumColumns = 2; end
tline = xline(axc, 0, '-', 'Color', [0.2 0.2 0.2], 'HandleVisibility', 'off');
set(axc, 'FontSize', 11);

if isempty(tStill)
    vw = VideoWriter(dst, 'MPEG-4'); vw.FrameRate = FPS; vw.Quality = 92; open(vw);
    frames = 0:round((tEnd + HOLD) * FPS);
else
    frames = round(min(tStill, tEnd) * FPS);
end
for f = frames
    t = min(f / FPS, tEnd);
    for i = 1:nR
        r = runs{i}; pp = double(r.p); n = size(pp, 1);
        ts = min(t, double(r.t(end)));
        pos = interp_rows(pp, ts / DT);
        k = min(floor(ts / DT) + 1, numel(r.clear));
        kv = min(floor(ts / DT) + 1, size(r.vis, 1));
        % obstacles react to each UAV: every tile draws the obstacles of its own run
        [c_i, r_i] = interp_obs(OC{i}, OR{i}, ts, DT);
        for m = 1:M
            if overt(m)
                set(P{i}.obs(m), 'Matrix', makehgtform('translate', [c_i(m,1:2) 0], 'scale', [r_i(m) r_i(m) 1]));
            else
                set(P{i}.obs(m), 'Matrix', makehgtform('translate', c_i(m,:), 'scale', r_i(m)));
            end
            if ~isempty(P{i}.sens)      % limited sensor: objects the UAV does not see are faint
                if r.vis(kv, m) > 0.5, fa = 0.8; else, fa = 0.12; end
                set(P{i}.surf(m), 'FaceAlpha', fa);
            end
            if P{i}.hasMem               % remembered hidden object at its predicted position
                mm = double(r.mem); mc = double(r.mem_c); kq = min(kv, size(mm, 1));
                if mm(kq, m) > 0.5
                    g = reshape(mc(kq, m, :), 1, 3);
                    if kq < size(mm, 1) && mm(kq + 1, m) > 0.5
                        al = ts / DT - floor(ts / DT);
                        g = (1 - al) * g + al * reshape(mc(kq + 1, m, :), 1, 3);
                    end
                    set(P{i}.ghost(m), 'Matrix', makehgtform('translate', g, 'scale', r_i(m)), 'Visible', 'on');
                else
                    set(P{i}.ghost(m), 'Visible', 'off');
                end
            end
            set(P{i}.ring(m), 'Matrix', makehgtform('translate', [c_i(m,1:2) 0.02], 'scale', r_i(m) + 0.5));
        end
        kk = min(floor(ts / DT) + 1, n);
        tr = [pp(1:kk, :); pos];
        set(P{i}.trail, 'XData', tr(:,1), 'YData', tr(:,2), 'ZData', tr(:,3));
        set(P{i}.shadow, 'XData', tr(:,1), 'YData', tr(:,2), 'ZData', 0.01 + 0*tr(:,3));
        done = t >= double(r.t(end));
        pl = cellget(r.plan, kv);
        if ~isempty(pl) && ~done
            set(P{i}.plan, 'XData', pl(:,1), 'YData', pl(:,2), 'ZData', pl(:,3));
        else
            set(P{i}.plan, 'XData', nan, 'YData', nan, 'ZData', nan);
        end
        co = cellget(r.coarse, kv);
        if ~isempty(co) && ~done
            set(P{i}.coarse, 'XData', co(:,1), 'YData', co(:,2), 'ZData', co(:,3));
        else
            set(P{i}.coarse, 'XData', nan, 'YData', nan, 'ZData', nan);
        end
        set(P{i}.uav, 'Matrix', makehgtform('translate', pos));
        if ~isempty(P{i}.sens)
            hd = double(r.hd); kh = min(kv, size(hd, 1));
            set(P{i}.sens, 'Matrix', makehgtform('translate', pos, 'zrotate', atan2(hd(kh, 2), hd(kh, 1))));
        end
        cl_now = double(r.clear(k)); cbf_on = double(r.cbf(min(kv, numel(r.cbf)))) > 0.5;
        if cl_now < 0 && isnan(P{i}.firstColl)
            P{i}.firstColl = t;
            set(P{i}.coll, 'XData', pos(1), 'YData', pos(2), 'ZData', pos(3));
        end
        if cl_now < 0 && ~done
            fc = [0.95 0.1 0.1]; status = 'COLLISION!';
        elseif ~done && (pos(3) < 0.75 || pos(3) > zcl + 0.05)
            fc = [0.6 0.1 0.8]; status = 'OUTSIDE THE FLIGHT BAND';
        elseif cbf_on && ~done
            fc = [1.0 0.55 0.0]; status = 'CBF modifying the command';
        else
            fc = P{i}.col; status = '';
        end
        set(P{i}.rot, 'FaceColor', fc);
        sofar = min(double(r.clear(1:k)));
        % the trace samples clearance every 0.25 s; the simulator also checks mid-steps,
        % so once the flight is over show the official minimum (matches the result tables)
        if done && ~isempty(r.min_clear), sofar = min(sofar, double(r.min_clear)); end
        if done
            if double(r.reached) > 0.5
                status = sprintf('GOAL REACHED after %.1f s', double(r.flight));
            else
                status = 'TIME OUT, goal not reached';
            end
            if ~isempty(r.min_clear) && double(r.min_clear) < 0, status = [status '  (collided)']; end
            if double(r.z_min) < 0.75, status = [status '  (below floor)']; end
            if double(r.z_max) > zcl + 0.05, status = [status '  (above ceiling)']; end
        elseif t >= tEnd
            status = sprintf('still flying (ends at %.1f s)', double(r.flight));
        end
        set(P{i}.txt, 'String', sprintf('t = %4.1f s   min clearance = %+.2f m\n%s', ts, sofar, status));
        if sofar < 0
            set(P{i}.txt, 'Color', [0.85 0 0]);
        elseif sofar < 0.5
            set(P{i}.txt, 'Color', [0.75 0.45 0]);
        else
            set(P{i}.txt, 'Color', [0.1 0.1 0.1]);
        end
        tt = double(r.t(1:k)); cc = double(r.clear(1:k));
        set(hc(i), 'XData', tt(:), 'YData', min(cc(:), 3));
    end
    set(tline, 'Value', t);
    drawnow;
    if isempty(tStill)
        writeVideo(vw, print(fig, '-RGBImage', '-r120'));
    else
        imwrite(print(fig, '-RGBImage', '-r120'), dst);
    end
end
if isempty(tStill), close(vw); end
close(fig);
fprintf('wrote %s\n', dst);
end

function x = interp_rows(A, s)
n = size(A, 1); s = min(max(s, 0), n - 1);
i0 = floor(s) + 1; i1 = min(i0 + 1, n); w = s - floor(s);
x = (1 - w) * A(i0, :) + w * A(i1, :);
end

function [c, r] = interp_obs(C, R, t, DT)
n = size(C, 1); s = min(max(t / DT, 0), n - 1);
i0 = floor(s) + 1; i1 = min(i0 + 1, n); w = s - floor(s);
c = squeeze((1 - w) * C(i0, :, :) + w * C(i1, :, :)); if isvector(c), c = c(:)'; end
r = (1 - w) * R(i0, :) + w * R(i1, :); r = r(:);
end

function v = cellget(c, k)
v = [];
if iscell(c)
    if k <= numel(c), v = double(c{k}); end
end
if ~isempty(v) && size(v, 2) ~= 3, v = []; end
end
