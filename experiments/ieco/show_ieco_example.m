function show_ieco_example(exampleFile)
%SHOW_IECO_EXAMPLE Display the float baseline and selected IECO transform.
% Pass an example_000.mat produced by export_candidate. No toolbox required.
data = load(exampleFile);
figure('Color','w','Name','IECO development example','NumberTitle','off', ...
    'Position',[100 100 1100 700]);
tiledlayout(1,2,'TileSpacing','compact');
images = {data.baseline,data.filtered};
names = {'Baseline','Selected transform'};
for k = 1:2
    ax = nexttile;
    imagesc(ax,images{k},[0 1]);
    set(ax,'YDir','reverse');
    colormap(ax,parula(256)); colorbar(ax);
    xlabel(ax,'Frequency bin'); ylabel(ax,'Time frame');
    title(ax,names{k});
end
parameters = jsondecode(data.parameters_json);
heading = sprintf('%s | %s input',parameters.family,parameters.domain);
details = '';
if isfield(parameters,'clip')
    details = sprintf('Tiles %d x %d | clip %.4g | bins %d | blend %.3f', ...
        parameters.time_tiles,parameters.frequency_tiles,parameters.clip, ...
        parameters.bins,parameters.blend);
elseif isfield(parameters,'gamma')
    details = sprintf('Gamma %.4g',parameters.gamma);
elseif isfield(parameters,'a')
    details = sprintf('Log compression a = %.4g',parameters.a);
elseif isfield(parameters,'sigma_time')
    details = sprintf('Sigma: time %.3f, frequency %.3f | blend %.3f', ...
        parameters.sigma_time,parameters.sigma_frequency,parameters.blend);
end
sgtitle({heading;details},'Interpreter','none','FontSize',12);
end
