classdef CatSqzUtils
    methods (Static)
        function [X,P]=xp_op(N)
            a = [zeros(N-1,1), diag(sqrt(1:N-1)); zeros(1,N)];
            X = (a + a') / sqrt(2);
            P = (a - a') / (sqrt(2) * 1i);
        end
        function xi_list = best_catability(K_list, aa, alpha, X, P)
            % K: dimention = stellar rank+1
            if ~all(mod(K_list,2) == 0) && ~all(mod(K_list,2) == 1)
                warning('⚠️ K_list contains a mix of even and odd elements. Consider using all even or all odd for consistency.');
            end
            sgn=(-1).^(K_list(1)-1);
            Ofull = CatSqzUtils.catability_operator(aa, alpha, X, P,sgn);
            xi_list = zeros(size(K_list));
            for i =1:length(K_list)
                K=K_list(i);
                Opom = Ofull(1:K,1:K);
                xi_list(i) = min(abs(eig(Opom)));
            end
        end
        function xi_list = best_best_catability(K_list, alpha, X, P)
            % K: dimention = stellar rank+1
            % best cat squeezing: sqrt(c0+1)=sqrt(alpha/sqrt(n+1/2))
            r0 = 10.*log10(sqrt(alpha./sqrt(K_list-1+0.5)+1));
            % r0_min=min(r0)
            % r0_max=max(r0)
            % rr = linspace(r0_min-3,r0_max+3, 101);
            rr = linspace(0,6, 101);
            aa_list = 10 .^ (rr/10);
            xi_list_list = zeros(length(aa_list), length(K_list));
            for i = 1:length(aa_list)
                xi_list_list(i,:) = CatSqzUtils.best_catability(K_list, aa_list(i), alpha, X, P);
            end
            [xi_list, idx_min] = min(xi_list_list, [], 1);
             % Check if the minimum is found at the edge
            for i = 1:length(idx_min)
                fprintf('🔍 Minimum for K = %d found at rr = %.2f dB. r0 = %.2f dB\n', K_list(i), rr(idx_min(i)), r0(i));
                if idx_min(i) == 1 || idx_min(i) == length(aa_list)
                    warning('⚠️ best_best_catability(): Minimum for K = %d found at edge of aa_list (rr = %.2f dB)', K_list(i), rr(idx_min(i)));
                end
            end
        end
        function xi_list = best_x2_squeezing(K_list, aa, X)
            % K: dimention = stellar rank+1
            if ~all(mod(K_list,2) == 0) && ~all(mod(K_list,2) == 1)
                warning('⚠️ K_list contains a mix of even and odd elements. Consider using all even or all odd for consistency.');
            end
            sgn=(-1).^(K_list(1)-1);
            Ofull = CatSqzUtils.x2_squeezing_operator(aa, X, sgn);
            xi_list = zeros(size(K_list));
            for i =1:length(K_list)
                K=K_list(i);
                Opom = Ofull(1:K,1:K);
                xi_list(i) = min(abs(eig(Opom)));
            end
        end
        function xi_list = best_best_x2_squeezing(K_list, X)
            % K: dimention = stellar rank+1
            r0 = 10/2.*log10(K_list-1+0.5);
            r0_min=min(r0);
            r0_max=max(r0);
            rr = linspace(r0_min-3,r0_max+3, 101);
            % rr = linspace(-2,2, 51);
            aa_list = 10 .^ (rr/10);
            xi_list_list = zeros(length(aa_list), length(K_list));
            for i = 1:length(aa_list)
                xi_list_list(i,:) = CatSqzUtils.best_x2_squeezing(K_list, aa_list(i), X);
            end
            [xi_list, idx_min] = min(xi_list_list, [], 1);
             % Check if the minimum is found at the edge
            for i = 1:length(idx_min)
                fprintf('🔍 Minimum for K = %d found at rr = %.2f dB. r0 = %.2f dB\n', K_list(i), rr(idx_min(i)), r0(i));
                if idx_min(i) == 1 || idx_min(i) == length(aa_list)
                    warning('⚠️ best_best_x2_squeezing(): Minimum for K = %d found at edge of aa_list (rr = %.2f dB)', K_list(i), rr(idx_min(i)));
                end
            end
        end
        function O = parity_operator(eps,X,sgn)
            nn=0:1:length(X)-1;
            O = eps*(eye(length(X))-sgn*diag((-1).^nn))/2;
        end
        function O = catability_operator(aa,alpha, X, P,sgn)
            % aa: x=aa has blob
            % alpha: amplitude (separation) of cat
            sqz_fac= aa/alpha/sqrt(2);
            pom=(X/sqz_fac+1i*sqz_fac*P)^2/2 - alpha^2*eye(length(X));
            % pom=(X/sqz_fac+1i*sqz_fac*P)^2/2/alpha^2 - eye(length(X));
            eps=0.00001;
            O = pom'*pom+CatSqzUtils.parity_operator(eps,X,sgn);
            % O(1:5,1:5)
        end
        function O = x2_squeezing_operator(aa, X, sgn)
            % aa: x=aa has blob
            eps=0.001;
            pom=(X/aa)^2 - eye(length(X));
            O = pom'*pom+CatSqzUtils.parity_operator(eps,X,sgn);
        end
        
        function out = checkCatability_opt(rho, normalize, sgn, fix_alpha, alpha0)
            if nargin < 4
                fix_alpha = false; % Default: optimize both a and alpha
            end
        
            ND = length(rho(1,:));
            [Xg, Pg] = CatSqzUtils.xp_op(300);
        
            if normalize
                % Calculate variances
                X2 = Xg^2;  X2_exp = real(trace(rho * X2(1:ND, 1:ND)));
                P2 = Pg^2;  P2_exp = real(trace(rho * P2(1:ND, 1:ND)));
        
                blob_variance = 1 / (4 * P2_exp);
                a0 = sqrt(max(X2_exp - blob_variance, 0));
                if ~fix_alpha
                    alpha0 = a0 * sqrt(P2_exp * 2) / sqrt(2); % compute alpha0 if not provided
                end
            else
                a0 = 1;
                if ~fix_alpha
                    alpha0 = 1; % default alpha0 if not provided
                end
            end
        
            if fix_alpha
                if nargin < 5
                    error('When fix_alpha = true, you must provide alpha0.');
                end
                % Only optimize over log10(a), alpha is fixed
                objFun = @(log_a) computeXi([log_a, log10(alpha0)]);
                x0 = log10(max(a0, 1e-3));
            else
                % Optimize over log10(a) and log10(alpha)
                objFun = @(params) computeXi(params);
                x0 = [log10(max(a0, 1e-3)), log10(max(alpha0, 1e-3))];
            end
        
            options = optimset('Display', 'off', 'TolX', 1e-6, 'TolFun', 1e-8);
        
            % Run optimization
            if fix_alpha
                [opt_a, minXi] = fminsearch(objFun, x0, options);
                aa_opt = 10^(opt_a);
                alpha_opt = alpha0;
            else
                [optParams, minXi] = fminsearch(objFun, x0, options);
                aa_opt = 10^(optParams(1));
                alpha_opt = 10^(optParams(2));
            end
        
            out = {minXi, aa_opt, alpha_opt};
        
            % ===== Nested Function =====
            function xi = computeXi(params)
                aa = 10^(params(1));
                alpha = 10^(params(2));
        
                pom1 = CatSqzUtils.catability_operator(aa, alpha, Xg, Pg, sgn);
                Otot1 = pom1(1:ND, 1:ND);
                xi = real(trace(rho * Otot1));
            end
        end

        function out = checkCatability(rho, normalize,sgn)
            ND = length(rho(1,:));
            
            [Xg,Pg]=CatSqzUtils.xp_op(300);
            
            if normalize
                % Calculate variances
                X2 = Xg^2;  X2_exp = real(trace(rho * X2(1:ND,1:ND)));
                P2 = Pg^2;  P2_exp = real(trace(rho * P2(1:ND,1:ND)));
                
                % Compute r0 from variance ratio
                blob_variance = 1 / (4 * P2_exp);
                a0 = sqrt(max(X2_exp - blob_variance, 0));  % ensure non-negative
                % a0=sqrt(X2_exp);
                r0 = 10 * log10(a0);
                alpha0 = a0*sqrt(P2_exp*2)/sqrt(2);
                % Display results
                % fprintf('⟨X²⟩ = %.4f, ⟨P²⟩ = %.4f\n', X2_exp, P2_exp);
                % fprintf('→ Suggested rr center = %.4f\n', r0);
                % fprintf('a0 = %.4f\n', a0);
                % fprintf('alpha0 = %.4f\n', alpha0);
            else
                r0 = 0;
                alpha0=1;
            end
            
            
            NA = 101;
            rr = linspace(r0 - 6, r0 + 6, NA); 
            aa = 10.^(rr/10);
            NA_alpha = 31;
            rr_alpha = linspace(- 3, + 3, NA_alpha); 
            alpha = alpha0*10.^(rr_alpha/10);
            xi1 = 2*ones(NA,NA_alpha);
           
            for kalpha=1:length(alpha)
                for ka = 1:length(aa)
                    pom1=CatSqzUtils.catability_operator(aa(ka), alpha(kalpha), Xg, Pg, sgn);
                    Otot1 = pom1(1:ND,1:ND);
                    pom = real(trace(rho*Otot1));
                    xi1(ka,kalpha) = pom;
                end
            end
            [minxi1, I] = min(xi1,[],'all');
            [index_a, index_alpha] = ind2sub(size(xi1), I);
            % Warn if optimal value is on the edge
            if index_a == 1 || index_a == length(aa) || index_alpha == 1 || index_alpha == length(alpha)
                warning(['⚠️ Optimal squeezing found at the edge of the scan range ' ...
                         '(aa = %.4f, alpha = %.4f).\n' ...
                         'Consider expanding the scan range.\n' ...
                         'Current aa range: [%.4f, %.4f], alpha range: [%.4f, %.4f].'], ...
                         aa(index_a), alpha(index_alpha), ...
                         aa(1), aa(end), alpha(1), alpha(end));
            end

            % fprintf('→ Optimal rr = %.4f\n', log10(aa(I))*10);
            out = {minxi1 aa(index_a) alpha(index_alpha) xi1};
        end
        function out = checkX2Sqz(rho, normalize, sgn)
            ND = length(rho(1,:));
            
            [Xg,~]=CatSqzUtils.xp_op(300);
            
            if normalize
                % Calculate variances
                X2 = Xg^2;  X2_exp = real(trace(rho * X2(1:ND,1:ND)));
                
                % Compute r0 from variance ratio
                a0=sqrt(X2_exp);
                r0 = 10 * log10(a0);
                % Display results
                % fprintf('⟨X²⟩ = %.4f\n', X2_exp);
                % fprintf('→ Suggested rr center = %.4f\n', r0);
                % fprintf('a0 = %.4f\n', a0);
            else
                r0 = 0;
            end
            % fprintf('⟨X²⟩ = %.4f, ⟨P²⟩ = %.4f\n', X2_exp, P2_exp);
            % fprintf('→ Suggested rr center = %.4f\n', r0);index_a
            
            NA = 101;
            rr = linspace(r0 - 3, r0 + 3, NA); 
            aa = 10.^(rr/10);
            xi1 = 2*ones(NA);
           
            for ka = 1:length(aa)
                pom1=CatSqzUtils.x2_squeezing_operator(aa(ka), Xg, sgn);
                Otot1 = pom1(1:ND,1:ND);
                pom = real(trace(rho*Otot1));
                xi1(ka) = pom;
            end
            
            [minxi1, I] = min(xi1,[],'all');
            % Warn if optimal value is on the edge
            if I == 1 || I == length(rr)
                warning('⚠️ Optimal squeezing found at the edge of the scan range (rr = %.4f). Consider expanding the range.', log10(aa(I))*10);
            end
            % fprintf('→ Optimal rr = %.4f\n', log10(aa(I))*10);
            out = {minxi1 aa(I) xi1};
        end
        function out = checkX2Sqz_opt(rho, normalize, sgn)
            ND = length(rho(1, :));
            [Xg, ~] = CatSqzUtils.xp_op(300);

            if normalize
                X2 = Xg^2;  X2_exp = real(trace(rho * X2(1:ND, 1:ND)));
                a0 = sqrt(X2_exp);
                r0 = 10 * log10(a0);
            else
                r0 = 0;
            end
            objective = @(rr) real(trace(rho * CatSqzUtils.slice_operator( ...
                CatSqzUtils.x2_squeezing_operator(10^(rr / 10), Xg, sgn), ND)));
            rr_opt = fminsearch(objective, r0);
          
            a_opt = 10^(rr_opt / 10);
            min_xi = objective(rr_opt);

            out = {min_xi, a_opt};
        end
        function O_slice = slice_operator(O, ND)
            O_slice = O(1:ND, 1:ND);
        end

    end
end