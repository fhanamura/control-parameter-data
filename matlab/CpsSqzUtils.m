classdef CpsSqzUtils
    methods (Static)
        function [X,P]=xp_op(N)
            a = [zeros(N-1,1), diag(sqrt(1:N-1)); zeros(1,N)];
            X = (a + a') / sqrt(2);
            P = (a - a') / (sqrt(2) * 1i);
        end
        function xi_list = best_nls(K_list, lambda, d, X, P)
            % K: dimention = stellar rank+1
            Ofull = CpsSqzUtils.cps_operator(lambda, d, X, P);
            xi_list = zeros(size(K_list));
            for i =1:length(K_list)
                K=K_list(i);
                Opom = Ofull(1:K,1:K);
                xi_list(i) = min(abs(eig(Opom)));
            end
        end
        function xi_list = best_best_nls(K_list, X, P)
            % K: dimension = stellar rank + 1
            n_list = K_list - 1;
        
            % Initial guess for lambda and d
            lambda0 = (2.*n_list).^(1/6);
            d0 = -sqrt(n_list) .* (lambda0);
            
            % Search range for lambda and d
            lambda_list = linspace(min(lambda0) * 0.9, max(lambda0) * 1.2, 31);
            d_list = linspace(min(d0) - 1, max(d0) + 1, 31);
        
            % Preallocate storage
            xi_list_list = zeros(length(lambda_list), length(d_list), length(K_list));
        
            % Evaluate xi over the grid
            for i = 1:length(lambda_list)
                for j = 1:length(d_list)
                    xi_list_list(i, j, :) = CpsSqzUtils.best_nls(K_list, lambda_list(i), d_list(j), X, P);
                end
            end
            xi_list = zeros(size(K_list));  % Preallocate result
            for k = 1:length(K_list)
                % Extract 2D slice for this K
                xi_slice = xi_list_list(:, :, k);
                % Find minimum and linear index
                [xi_list(k), linear_idx] = min(xi_slice(:));
        
                % Convert linear index to (i, j)
                [lambda_idx_min, d_idx_min] = ind2sub([length(lambda_list), length(d_list)], linear_idx);
        
                 % Extract actual lambda and d values
                lambda_val = lambda_list(lambda_idx_min);
                d_val = d_list(d_idx_min);

                fprintf('🔍 Minimum for K = %d found at lambda = %.2f, d = %.2f\n', K_list(k), lambda_val, d_val);
                % Edge warning with value
                if lambda_idx_min == 1 || lambda_idx_min == length(lambda_list) || ...
                   d_idx_min == 1 || d_idx_min == length(d_list)
                    warning(['⚠️ Minimum for K = %d is at the edge of the scan range.\n' ...
                     'Found: lambda = %.4f (Range: [%.4f, %.4f]), d = %.4f (Range: [%.4f, %.4f])'], ...
                     K_list(k), lambda_val, lambda_list(1), lambda_list(end), ...
                     d_val, d_list(1), d_list(end));
                end
            end
        end

        function O = parity_operator(eps,X,sgn)
            nn=0:1:length(X)-1;
            O = eps*(eye(length(X))-sgn*diag((-1).^nn))/2;
        end
        function O = cps_operator(lambda, d, X, P)
            % lambda: scaling factor
            % d: displacement
            pom=P*lambda-X^2/sqrt(2)/lambda^2-d*eye(length(X));
            O = pom'*pom;
        end

        function out = checkNLS_opt(rho)
            ND = length(rho(1,:));
            [Xg, Pg] = CpsSqzUtils.xp_op(300);
            X2 = Xg^2;  X2_exp = real(trace(rho * X2(1:ND,1:ND)));
            P2 = Pg^2;  P2_exp = real(trace(rho * P2(1:ND,1:ND)));
            P_exp = real(trace(rho * Pg(1:ND,1:ND)));
            lambda0 = sqrt(P2_exp/X2_exp^2);
            d0=P_exp*2;
            
            % Optimize over lambda and d
            objFun = @(params) computeXi(params);
            x0 = [lambda0,d0];
           
            options = optimset('Display', 'off', 'TolX', 1e-6, 'TolFun', 1e-8);
        
            % Run optimization
           
            [optParams, minXi] = fminsearch(objFun, x0, options);
            lambda_opt = optParams(1);
            d_opt = optParams(2);
            % fprintf('        lambda0 = %.4f, d0 = %.4f, lambda = %.4f, d = %.4f, xi = %.4f\n', lambda0, d0, lambda_opt, d_opt, minXi);
            out = {minXi, lambda_opt, d_opt};
        
            % ===== Nested Function =====
            function xi = computeXi(params)
                lambda = params(1);
                d = params(2);
                pom1 = CpsSqzUtils.cps_operator(lambda,d,Xg,Pg);
                Otot1 = pom1(1:ND, 1:ND);
                xi = real(trace(rho * Otot1));
            end
        end

    end
end