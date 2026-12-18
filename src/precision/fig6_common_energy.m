function curves = fig6_common_energy(profiles,physical)
%FIG6_COMMON_ENERGY Match methods at equal e1_bar.
% Each row of the profiles table gives the method, root NMSE targets
% eps1...eps5, fractional accuracy and cross-entropy for one profile.
% physical contains the held-out designs from generate_fig6_physical.
% The Fig. 6 x-axis is realized waveform energy per MAC in (18). The
% training budget Gamma_0 in (36) is used to learn the profiles offline.

eps0 = physical.test_uniform_eps(:);
candidateJ = physical.test_rf_layer_joules_all_clients;
% candidateJ(drop,ell,probe) sums waveform joules across K clients.
% For a fixed beam, |beta_k| scales as eps0/epsilon by (19), (22).
% Hence E_rf*eps0^2 is the cost per unit gamma = 1/epsilon^2. For each
% drop and layer both methods use the least costly candidate beam.
gainCost = min(candidateJ .* reshape(eps0.^2,1,1,[]),[],3);
nd = size(gainCost,1);
names = ["uniform","mixed"];
sets = cell(1,numel(names));
low = 0;
high = inf;
for k = 1:numel(names)
    selected = profiles(profiles.method==names(k),:);
    targets = selected{:,{'eps1','eps2','eps3','eps4','eps5'}};
    assert(~isempty(targets) && all(targets(:)>0));
    % Broadcast over [profile, drop, layer]. The square root below is
    % the norm of all client scales, an upper bound on every |beta_k|.
    joules = reshape(gainCost,1,nd,5) ./ reshape(targets.^2,[],1,5);
    ampBound = sqrt(joules ./ reshape(physical.tw*physical.px_ref/physical.rho,1,1,5));
    assert(all(ampBound(:) < physical.beta_max));
    % Convert client-summed joules to e1_bar. Intersect all observed
    % energy ranges, including both methods, to avoid extrapolation.
    energy = sum(joules,3)/(double(physical.real_mac_count)*double(physical.n_clients));
    low = max(low,max(min(energy,[],1)));
    high = min(high,min(max(energy,[],1)));
    sets{k}=struct('energy',energy,'acc',selected.accuracy,'ce',selected.cross_entropy);
end
assert(low>0 && high>low);

% Locate each drop's accuracy and cross-entropy on the same 18-point
% log-energy grid before averaging across drops.
grid = exp(linspace(log(low),log(high),18)).';
grid([1 end])=[low high];
curves=table(grid,'VariableNames',{'energy_j_per_real_mac'});
for k=1:numel(names)
    s=sets{k};
    a=zeros(numel(grid),nd); ce=a;
    for d=1:nd
        [energy,idx]=sort(s.energy(:,d));
        assert(all(diff(energy)>0));
        a(:,d)=interp1(log(energy),s.acc(idx),log(grid),'linear');
        ce(:,d)=interp1(log(energy),s.ce(idx),log(grid),'linear');
    end
    curves.(names(k)+"_accuracy")=mean(a,2);
    curves.(names(k)+"_cross_entropy")=mean(ce,2);
end
assert(all(isfinite(curves{:,:}),'all'));
end
