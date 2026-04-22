sgn=-1;
cutoff=50;
max_n=30;
if sgn == -1
n_list=1:2:max_n;
else
n_list=2:2:max_n;
end
s0_list=linspace(0,1.2,31);
calculate=true;
savedata = true;
if calculate
    [min_xi, xi_best, optimal_s0] = nps_x2_sqz(n_list,cutoff);
    [xi_matrix]= nps_x2_sqz_s0(n_list,s0_list,cutoff);
end
% Plotting (each color corresponds to s0)
figure; hold on;


% Define colormap
cmap_name = 'turbo';  % Change to 'jet', 'hsv', 'hot', etc.

% Create the colormap (full)
full_cmap = colormap(cmap_name);  % MATLAB default: returns ~256 colors

% Extract specific number of colors you need
N = length(s0_list);
color_indices = round(linspace(1, size(full_cmap, 1), N));  % Evenly pick colors
colors = full_cmap(color_indices, :);

for idx_d0 = length(s0_list):-1:1
    plot(n_list, xi_matrix(:, idx_d0), 'o-', 'Color', colors(idx_d0, :), ...
         'LineWidth', 1.5, 'MarkerSize', 6);
end
plot(n_list, xi_best, 'k--', ...
         'LineWidth', 1.5, 'MarkerSize', 6);
plot(n_list, min_xi, 'o-', 'Color', [0.5 0.5 0.5], 'LineWidth', 1.5);
% xlabel('n');
% ylabel('\xi');
% title('Squeezing vs. n for Different \delta_0 (Color Encodes \delta_0)');
% set(gca, 'YScale', 'log');
% grid on;
axis([0 31 0.0 0.5])

% Add colorbar for s0
colormap(cmap_name);  % For colorbar
c = colorbar;
c.Ticks = linspace(0, 1, 5);  % Adjust tick density as needed
c.TickLabels = arrayfun(@(x) sprintf('%.2f', x), linspace(min(s0_list), max(s0_list), 5), 'UniformOutput', false);
c.Label.String = '\delta_0';

% Plot optimal d0 vs n
figure; hold on;
plot(n_list, optimal_s0, 'ko-', 'LineWidth', 1.5);
% xlabel('n');
% ylabel('Optimal \delta_0');
% title('Optimal \delta_0 vs. n');
% grid on;

fig_folder = 'figures';
if savedata
    if sgn == -1
        filename= 'cat_odd_s0_plot.mat';
    else
        filename= 'cat_even_s0_plot.mat';
    end
    fig_path_mat = filename;
    save(fig_path_mat, 'n_list', 's0_list', 'min_xi', 'xi_best', ...
        'optimal_s0', 'xi_matrix');
    fprintf('✅ Saved data to %s\n', fig_path_mat);
end