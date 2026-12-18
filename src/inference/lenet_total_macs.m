function count = lenet_total_macs(metaNet)
%LENET_TOTAL_MACS Count the Table I MACs for one image at one client.
% The four real products in each complex multiplication give 4*M*N*P
% real-valued MACs per layer. The five layers sum to 1,666,080 MACs.
% The denominator in (17) multiplies this count by the K clients.

layers = build_lenet_layer_table(metaNet);
count = 4*sum([layers.M].*[layers.N].*[layers.P]);
end
