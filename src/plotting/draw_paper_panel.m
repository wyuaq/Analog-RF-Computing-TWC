function fig = draw_paper_panel(id,data)
%DRAW_PAPER_PANEL Plot one panel from the current simulation.
% Figs. 4–6 pass objective histories, timings and energy curves directly.
% Figs. 7–10 pass the experiment result with its numeric summary table.

[page,box,key] = panel_layout(id);
fig = figure('Visible','off','WindowStyle','normal','Color','w', ...
    'Units','points','Position',[50 50 page],'PaperUnits','points', ...
    'PaperSize',page,'PaperPosition',[0 0 page],'InvertHardcopy','off');
font = 30;
if strcmp(id,'4b'), font = 29.407504; end
ax = axes('Parent',fig,'Units','points','PositionConstraint','innerposition', ...
    'Position',box,'Box','on','LineWidth',1.2,'Color','w', ...
    'FontName','Times New Roman','FontSize',font,'TickLabelInterpreter','latex');
ax.LabelFontSizeMultiplier = 1.2;
ax.XLabel.Interpreter = 'latex';
ax.YLabel.Interpreter = 'latex';
hold(ax,'on');
grid(ax,'on');
blue = [.066 .443 .745];
orange = [.866 .329 0];
magenta = [.85 0 .85];
purple = [.50 .20 .70];
style = {'LineWidth',2.2,'MarkerSize',9,'Clipping','off'};
filled = [style {'MarkerFaceColor','w'}];

switch id
    case '4a'
        ax.YScale = 'log';
        for i = 1:numel(data.cases)
            c = data.cases{i};
            % The first recorded objective is the feasible seed at i=0.
            full = c.full.objHist;
            reduced = c.reduced.objHist;
            plot(ax,0:numel(full)-1,full,'-','Color',c.cfg.color,'LineWidth',2.2, ...
                'DisplayName',['Full-dimensional, ' c.cfg.legendMath]);
            plot(ax,0:numel(reduced)-1,reduced,'o','Color',c.cfg.color,filled{:}, ...
                'DisplayName',['Reduced-dimensional, ' c.cfg.legendMath]);
        end
        xlabel(ax,'Number of iterations');
        ylabel(ax,'Objective value of P1');
        xlim(ax,[0 30]); xticks(ax,0:5:30);
        ylim(ax,[1e-4 .1]);

    case '4b'
        ax.YScale = 'log';
        plot(ax,data.cfg.NtList,data.runtimePerIter_full,'-o','Color',blue,filled{:}, ...
            'DisplayName','Full-dimensional');
        plot(ax,data.cfg.NtList,data.runtimePerIter_reduced,'-s','Color',orange,filled{:}, ...
            'DisplayName','Reduced-dimensional');
        xlabel(ax,'Number of BS antennas $N_{\mathrm{t}}$');
        ylabel(ax,'Average runtime per SCA iteration (s)');
        xlim(ax,[0 1200]); xticks(ax,0:200:1200);
        % Measured runtime depends on the machine. Expand only if needed.
        seconds = [data.runtimePerIter_full(:); data.runtimePerIter_reduced(:)];
        limits = [.2 10];
        if min(seconds)<limits(1), limits(1) = 10^floor(log10(min(seconds))); end
        if max(seconds)>limits(2), limits(2) = 10^ceil(log10(max(seconds))); end
        ylim(ax,limits);

    case '5a'
        ax.XScale = 'log';
        t = sortrows(data.curve,'total_j_per_real_mac');
        % Both curves use the same measured accuracies. Omit only the
        % highest total-energy point to keep the digital marker distinct.
        shown = t(1:end-1,:);
        % Thin only the circle markers near the accuracy plateau.
        high = find(shown.accuracy >= .95);
        marks = find(shown.accuracy < .95);
        if ~isempty(high)
            [~,target] = min(abs(shown.accuracy-.977));
            marks = unique([marks;high(1);target;high(end)]);
        end
        plot(ax,shown.total_j_per_real_mac,shown.accuracy,'-o','Color',blue, ...
            filled{:},'MarkerIndices',marks,'DisplayName','$\bar e_{\mathrm{client}}$');
        plot(ax,t.rf_j_per_real_mac,t.accuracy,'k--','LineWidth',2.2,'DisplayName','$\bar e_1$');
        xline(ax,t.adc_j_per_real_mac(1),'-.','Color',magenta,'LineWidth',1.65,'DisplayName','$\bar e_2$');
        xline(ax,t.fft_j_per_real_mac(1),'-.','Color',purple,'LineWidth',1.65,'DisplayName','$\bar e_3$');
        yline(ax,data.digitalAccuracy,'k--','LineWidth',1.65,'HandleVisibility','off');
        plot(ax,t.digital_reference_j_per_real_mac(1),data.digitalAccuracy,'rx', ...
            'MarkerSize',12,'LineWidth',2,'DisplayName','$e_{\mathrm{digital}}$');
        xlabel(ax,'Client energy per MAC (J/MAC)','FontSize',33);
        ylabel(ax,'Classification accuracy');
        xlim(ax,[3.5e-16 3.45e-12]); xticks(ax,10.^(-15:-12));
        ax.XMinorTick = 'on'; ax.XMinorGrid = 'off';
        minor = (2:9)' * 10.^(-16:-12);
        ax.XAxis.MinorTickValues = minor(minor>ax.XLim(1) & minor<ax.XLim(2));
        ylim(ax,[.14 1]); yticks(ax,.2:.2:1); ytickformat(ax,'%.2f');

    case '5b'
        ax.XScale = 'log';
        ax.YScale = 'log';
        t = data.curve;
        distances = unique(t.distance_m);
        markers = {'-o','-s'};
        colors = {blue,orange};
        for i = 1:numel(distances)
            d = distances(i);
            row = sortrows(t(t.distance_m==d,:),'bs_j_per_mac');
            label = sprintf('Proposed, $d_{\\mathrm{2D}}\\!=\\!%g$ m',d);
            plot(ax,row.bs_j_per_mac,row.client_j_per_mac,markers{i}, ...
                'Color',colors{i},filled{:},'DisplayName',label);
        end
        yline(ax,data.digitalEnergy,'-.','Color',[133 22 209]/255,'LineWidth',3, ...
            'DisplayName','Digital computing');
        xlabel(ax,'BS energy per MAC (J/MAC)');
        ylabel(ax,'Client energy per MAC (J/MAC)');
        xlim(ax,[1e-13 1e-5]); xticks(ax,10.^(-13:2:-5));
        ylim(ax,[min(7e-14,.85*min(t.client_j_per_mac)) 1e-7]);
        yticks(ax,10.^(-13:2:-7));
        set(ax.XLabel,'Units','normalized','Position',[.5 -.142 0],'VerticalAlignment','middle');
        set(ax.YLabel,'Units','normalized','Position',[-.151 .5 0],'VerticalAlignment','middle');

    case {'6a','6b'}
        % The common x-axis is realized waveform energy, e1_bar in (18).
        ax.XScale = 'log';
        x = data.energy_j_per_real_mac;
        if strcmp(id,'6a')
            uniform = data.uniform_cross_entropy;
            mixed = data.mixed_cross_entropy;
            ylabel(ax,'Cross entropy');
            top = max(1,ceil(max([uniform;mixed])));
            ylim(ax,[0 top]); yticks(ax,0:top);
        else
            uniform = data.uniform_accuracy;
            mixed = data.mixed_accuracy;
            ylabel(ax,'Classification accuracy');
            ylim(ax,[.4 1]); yticks(ax,.4:.1:1); ytickformat(ax,'%.2f');
        end
        plot(ax,x,uniform,'-o','Color',blue,style{:},'DisplayName','Uniform-precision inference');
        plot(ax,x,mixed,'-s','Color',orange,style{:},'DisplayName','Mixed-precision inference');
        xlabel(ax,'Client energy $\bar e_1$ per MAC (J/MAC)','FontSize',33);
        xlim(ax,[min(x) max(x)]);
        xticks(ax,10.^(ceil(log10(min(x))):floor(log10(max(x)))));

    case '7'
        t = sortrows(data.summary,'CSIErrorNMSE');
        plot(ax,t.CSIErrorNMSE,t.MeanAccuracy,'-o','Color',[0 .447 .741],style{:}, ...
            'DisplayName','Imperfect CSI');
        yline(ax,t.MeanAccuracy(t.CSIErrorNMSE==0),'r--','LineWidth',2.2, ...
            'DisplayName','Perfect CSI');
        xlabel(ax,'Normalized CSI error');
        ylabel(ax,'Classification accuracy');
        xlim(ax,[0 .5]); xticks(ax,0:.1:.5);
        ylim(ax,[.970 .990]); yticks(ax,.970:.005:.990);

    case '8'
        t = data.summary;
        plot(ax,t.AggregateRF_EVM,t.ClassificationAccuracy,'-o','Color',blue,filled{:});
        xlabel(ax,'Aggregate residual RF EVM $\xi$');
        ylabel(ax,'Classification accuracy');
        xlim(ax,[0 .2]); xticks(ax,0:.05:.2);
        ylim(ax,[.955 .990]); yticks(ax,.955:.005:.990);

    case '9'
        t = data.summary;
        margins = unique(t.DesignMargin_dB);
        markers = {'-o','-s'};
        colors = {blue,orange};
        for i = 1:numel(margins)
            % The full sweep also records a stress point below -3 dB.
            use = t.DesignMargin_dB==margins(i) & t.ActualToReferencePower_dB>=-3;
            plot(ax,t.ActualToReferencePower_dB(use),t.ClassificationAccuracy(use), ...
                markers{i},'Color',colors{i},filled{:},'DisplayName',sprintf('%g-dB margin',margins(i)));
        end
        xlim(ax,[-3 6]); xticks(ax,-3:3:6);
        ylim(ax,[.970 .995]); yticks(ax,.970:.005:.995);
        xlabel(ax,'$10\log_{10}(\bar S_k^{(\ell)}/\bar S_{\mathrm{ref}}^{(\ell)})$ (dB)');
        ylabel(ax,'Classification accuracy');

    case '10'
        ax.XScale = 'log';
        ax.YScale = 'log';
        t = data.summary;
        % Convert the four simulated energy series from pJ/MAC to J/MAC.
        plot(ax,t.N,t.UsefulTotal_pJ_per_real_MAC*1e-12,'-o','Color',blue,filled{:}, ...
            'DisplayName','$\bar e_{\mathrm{client}}$');
        plot(ax,t.N,t.E1_pJ_per_real_MAC*1e-12,'k--','LineWidth',2.2,'DisplayName','$\bar e_1$');
        plot(ax,t.N,t.E2_pJ_per_real_MAC*1e-12,'-.','Color',magenta,'LineWidth',1.65,'DisplayName','$\bar e_2$');
        plot(ax,t.N,t.E3_pJ_per_real_MAC*1e-12,'-.','Color',purple,'LineWidth',1.65, ...
            'DisplayName','$\bar e_3$');
        yline(ax,data.digitalReference_J_per_real_MAC,'r:','LineWidth',2.2, ...
            'DisplayName','$e_{\mathrm{digital}}$');
        xlim(ax,[min(t.N) max(t.N)]);
        xticks(ax,2.^(4:2:12)); xticklabels(ax,string(ax.XTick));
        ax.XMinorTick = 'off'; ax.XMinorGrid = 'off';
        ylim(ax,[1e-16 1e-11]); yticks(ax,10.^(-16:-12));
        xlabel(ax,'MVM input dimension $N$');
        ylabel(ax,{'Client energy per MAC','(J/MAC)'},'FontSize',33);
end

if ismember(id,{'7','8','9'}), ytickformat(ax,'%.3f'); end
if ~isempty(key)
    lg = legend(ax,'Interpreter','latex','FontSize',.9*font,'AutoUpdate','off', ...
        'FontName','Times New Roman','LineWidth',1.2,'Color','w');
    lg.Units = 'points';
    lg.IconColumnWidth = 30;
    lg.Position = key;
end
hold(ax,'off');
end

function [page,box,key] = panel_layout(id)
% Canvas size and [left bottom width height] of the axes and legend, in points.
% Fig. 7 includes extra room to the right of the two CSI labels.
switch id
    case '4a'
        page = [812 606]; box = [111.94 78.12 684.55 508.47]; key = [245.57 364.93 542.66 213.42];
    case '4b'
        page = [813 615]; box = [98.96 81.30 683.28 472.73]; key = [107.22 479.03 294.01 66.90];
    case '5a'
        page = [796 610]; box = [109.56 90.41 683.12 505.05]; key = [117.75 383.50 104.25 210];
    case '5b'
        page = [823 613]; box = [123.85 89.71 670.49 503.85]; key = [474.09 476.60 311.24 108.72];
    case '6a'
        page = [788 605]; box = [71.90 90.13 681.96 500.30]; key = [224.03 514.56 373.96 67.61];
    case '6b'
        page = [826 605]; box = [109.48 90.13 682.60 500.30]; key = [407.27 448.72 370.56 68.36];
    case '7'
        page = [836 622]; box = [119.96 87.70 686.25 509.25]; key = [128.25 96.25 216.50 68.25];
    case '8'
        page = [836 630]; box = [119.96 95.70 686.25 509.25]; key = [];
    case '9'
        page = [825 631]; box = [119.96 106.45 686.25 499.50]; key = [577.50 122.50 208.50 72.75];
    case '10'
        page = [885 616]; box = [169.12 94.15 675 509.25]; key = [176.62 103.15 104.25 210];
end
end
