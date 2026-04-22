n_list = 1:1:30;
d0_list = linspace(0.5, 1.5, 31);
calculate = true;
savedata = true;
cutoff=100;
if calculate
    [min_xi, xi_best, optimal_d0] = cps_nls(n_list,cutoff);
    [xi_matrix] = cps_nls_d0(n_list, d0_list, cutoff);
end


% Plotting with double axis
figure; hold on;

cmap_name = 'turbo';
full_cmap = colormap(cmap_name);
N = length(d0_list);
color_indices = round(linspace(1, size(full_cmap, 1), N));
colors = full_cmap(color_indices, :);

% Left Y-axis
yyaxis left;
linewidth=1.5;
markersize=6;
for idx_d0 = length(d0_list):-1:1
    plot(n_list, xi_matrix(:, idx_d0), 'o-', 'Color', colors(idx_d0, :), ...
         'LineWidth', linewidth, 'MarkerSize', markersize);
end

plot(n_list, xi_best, '-', 'Color', 'k', 'LineWidth', linewidth);
plot(n_list, min_xi, 'o-', 'Color', [0.5 0.5 0.5], 'LineWidth', linewidth, 'MarkerSize', markersize);
ylim([0.0 0.6]);

% Colorbar for left axis
colormap(cmap_name);
c = colorbar;
c.Ticks = linspace(0, 1, 5);
c.TickLabels = arrayfun(@(x) sprintf('%.2f', x), linspace(min(d0_list), max(d0_list), 5), 'UniformOutput', false);

% Set left axis color to black
ax = gca;
ax.YAxis(1).Color = 'k';  % Left axis color

% Right Y-axis
yyaxis right;
plot(n_list, optimal_d0, 'o-', 'Color', [0.5 0 0.5], 'LineWidth', linewidth, 'MarkerSize', markersize);  % Purple line
ylim([0.0 1.5]);

% Set right axis color to purple
ax.YAxis(2).Color = [0.5 0 0.5];  % Right axis color (purple)

% Set X-axis limits and font
% xlim([0 20]);
set(gca, 'FontName', 'Arial', 'FontSize', 12);

if savedata
    fig_path_mat = 'cps_d0_plot.mat';
    save(fig_path_mat, 'n_list', 'd0_list', 'min_xi', 'xi_best', ...
        'optimal_d0', 'xi_matrix');
    fprintf('✅ Saved data to %s\n', fig_path_mat);
end