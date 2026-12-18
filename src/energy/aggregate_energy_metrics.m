function metrics = aggregate_energy_metrics(layerEnergy)
%AGGREGATE_ENERGY_METRICS Compute the network averages in (17)–(18).
% Each cell contains one layer's energies from compute_energy_layer.
% Count a BS broadcast once and client energy once per receiver.

nLayers = numel(layerEnergy);
K = numel(layerEnergy{1}.E_client);
assert(K >= 1, 'aggregate_energy_metrics:NoClients', ...
    'Each layer must contain at least one client.');
macCount = zeros(nLayers,1);
bsEnergy = zeros(nLayers,1);
clientEnergy = zeros(nLayers,1);
componentEnergy = zeros(nLayers,3);

for ell = 1:nLayers
    E = layerEnergy{ell};
    macCount(ell) = E.macReal;
    bsEnergy(ell) = E.E_bs;
    clientEnergy(ell) = sum(E.E_client(:));
    % Eq. (18): convert all three columns back to joules across K clients.
    % e1 is a vector. The shared e2 and e3 each occur once per client.
    componentEnergy(ell,:) = E.macReal*[sum(E.e1(:)), K*E.e2, K*E.e3];
end

% Eq. (17) divides both totals by the MAC count across K clients.
totalMacs = K*sum(macCount);
metrics.e_bs_bar = sum(bsEnergy)/totalMacs;
metrics.e_client_bar = sum(clientEnergy)/totalMacs;

% Eq. (18) weights each layer by its MAC count.
components = sum(componentEnergy,1)/totalMacs;
metrics.e1_bar = components(1);
metrics.e2_bar = components(2);
metrics.e3_bar = components(3);
end
