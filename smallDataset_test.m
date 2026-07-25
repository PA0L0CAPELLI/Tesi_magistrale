% ---------------- SETUP E CARICAMENTO DATI -------------


percorso_cartella = '/Users/paolocapelli/Desktop/dataset_proxy';

% Creiamo l'imageDatastore.
% Questo è uno strumento di MATLAB che crea un catalogo di tutte le tue immagini 
% senza caricarle tutte insieme (il che bloccherebbe la memoria del Mac).
imds = imageDatastore(percorso_cartella, 'IncludeSubfolders', true);

% Creiamo la regola di pre-processing.
% Diciamo a MATLAB: "Ogni volta che leggi un'immagine, rimpiccioliscila a 64x64 pixel 
% e trasforma i suoi valori per farli stare tra -1 e 1".
imds.ReadFcn = @(loc) (double(imresize(imread(loc), [64 64])) / 255) * 2 - 1;

% Verifichiamo quante immagini ha trovato.
numero_immagini = numel(imds.Files);
disp(['Il dataset contiene ', num2str(numero_immagini), ' immagini in totale.']);

% Facciamo un test di lettura sulla prima immagine per verificare che funzioni tutto.
immagine_test = read(imds);
disp('Dimensione dell''immagine di test (dovrebbe essere 64x64):');
disp(size(immagine_test));
disp('Setup completato!');

% --------------- NOISE SCHEDULER E FORWARD PROCESS ---------------------

% Impostiamo il numero di time steps (T). 
% Lo teniamo basso (es. 200) per alleggerire il calcolo sulla CPU M1.
numTimeSteps = 200;

% Definiamo come cresce la varianza del rumore (beta) da t=1 a t=T.
% Usiamo un Linear Variance Schedule (da un valore molto piccolo a uno più grande).
beta = linspace(1e-4, 0.02, numTimeSteps);

% Calcoliamo gli alpha necessari per le formule matematiche della diffusione.
alpha = 1 - beta;

% alpha_bar è il prodotto cumulativo degli alpha fino al tempo t.
% Ci permette di saltare direttamente al time step 't' senza dover calcolare 
% tutti i passi precedenti uno per uno con un ciclo for.
alpha_bar = cumprod(alpha);


% Scegliamo alcuni time step specifici per la visualizzazione (es. 1, 50, 100, 200)
step_da_mostrare = [1, 50, 100, numTimeSteps];

figure('Name', 'Forward Diffusion Process', 'Position', [100, 100, 800, 250]);

for i = 1:length(step_da_mostrare)
    t_corrente = step_da_mostrare(i);
    
    % Applichiamo la funzione di diffusione
    [immagine_corrotta, ~] = forward_diffusion(immagine_test, t_corrente, alpha_bar);
    
    % MATLAB ha bisogno che i pixel siano tra 0 e 1 per mostrarli correttamente con imshow
    % Riportiamo i valori dal range [-1, 1] al range [0, 1]
    immagine_visiva = (immagine_corrotta + 1) / 2;
    
    % Creiamo il subplot
    subplot(1, 4, i);
    imshow(immagine_visiva);
    title(['Step T = ', num2str(t_corrente)]);
end


% -------------- ARCHITETTURA U-NET E LOSS FUNCTION ----------------------

disp('Costruzione della rete U-Net leggera...');

% Costruiamo i layer della U-Net
% Usiamo immagini 64x64 a 3 canali (RGB). Aggiungiamo un 4° canale per 
% passare il "time step" (t) direttamente come matrice spaziale.
inputSize = [64 64 4]; 

layers = [
    % Input
    imageInputLayer(inputSize, 'Normalization', 'none', 'Name', 'input')
    
    % --- Encoder (Discesa) ---
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv_enc_1')
    reluLayer('Name', 'relu_enc_1')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool_1') % Scende a 32x32
    
    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv_enc_2')
    reluLayer('Name', 'relu_enc_2')
    maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool_2') % Scende a 16x16
    
    % --- Bottleneck (Fondo della U) ---
    convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv_bottle')
    reluLayer('Name', 'relu_bottle')
    
    % --- Decoder (Risalita) ---
    transposedConv2dLayer(2, 64, 'Stride', 2, 'Name', 'up_1') % Risale a 32x32
    convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv_dec_1')
    reluLayer('Name', 'relu_dec_1')
    
    transposedConv2dLayer(2, 32, 'Stride', 2, 'Name', 'up_2') % Risale a 64x64
    convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv_dec_2')
    reluLayer('Name', 'relu_dec_2')
    
    % --- Output Layer ---
    % 3 filtri in uscita perché dobbiamo predire un rumore RGB (3 canali)
    convolution2dLayer(3, 3, 'Padding', 'same', 'Name', 'output_noise')
];

% Convertiamo l'array di layer in un "dlnetwork" 
% dlnetwork è il formato moderno di MATLAB per fare training custom
lgraph = layerGraph(layers);
net = dlnetwork(lgraph);

disp('U-Net inizializzata con successo!');


% % ------------ LOOP DI ADDESTRAMENTO E PROFILAZIONE CPU -----------------
% 
% disp('Inizio del training ridotto su CPU Apple M1...');
% 
% % 1. Impostiamo un addestramento simbolico: solo 3 epoche
% numEpochs = 3; 
% learningRate = 1e-4;
% 
% % Inizializzazione delle variabili per l'ottimizzatore Adam
% trailingAvg = [];
% trailingSqAvg = [];
% 
% % Vettore per memorizzare i tempi di calcolo
% tempi_epoca = zeros(1, numEpochs);
% 
% % 2. Loop di Addestramento
% for epoca = 1:numEpochs
%     % Riposizioniamo il cursore del datastore all'inizio per leggere di nuovo le immagini
%     reset(imds);
% 
%     % Inizio misurazione tempo per la singola epoca
%     tic;
% 
%     while hasdata(imds)
%         % Leggiamo un'immagine alla volta dal dataset proxy
%         img_corrente = read(imds);
% 
%         % Scegliamo un istante temporale 't' a caso in cui corrompere l'immagine
%         t_random = randi(numTimeSteps);
% 
%         % Generiamo l'immagine rumorosa e otteniamo il rumore reale che è stato aggiunto
%         [img_corrotta, rumore_reale] = forward_diffusion(img_corrente, t_random, alpha_bar);
% 
%         % La nostra U-Net richiede 4 canali: 3 per l'immagine RGB + 1 per il time step
%         % Creiamo una matrice spaziale (64x64) piena del valore t normalizzato (tra 0 e 1)
%         t_normalizzato = t_random / numTimeSteps;
%         time_step_matrix = repmat(t_normalizzato, [64, 64, 1]);
% 
%         % Convertiamo le matrici nel formato 'dlarray' (necessario per il Deep Learning Toolbox)
%         % L'etichetta 'SSCB' sta per Spatial, Spatial, Channel, Batch
%         x_t_dl = dlarray(img_corrotta, 'SSCB');
%         rumore_reale_dl = dlarray(rumore_reale, 'SSCB');
%         time_step_matrix_dl = dlarray(time_step_matrix, 'SSCB');
% 
%         % 3. Calcolo Loss e Gradienti tramite dlfeval (chiama la funzione modelLoss in fondo al file)
%         [loss, gradienti] = dlfeval(@modelLoss, net, x_t_dl, rumore_reale_dl, time_step_matrix_dl);
% 
%         % 4. Aggiornamento dei pesi della rete con l'ottimizzatore Adam
%         [net, trailingAvg, trailingSqAvg] = adamupdate(net, gradienti, trailingAvg, trailingSqAvg, epoca, learningRate);
%     end
% 
%     % Fine misurazione tempo per l'epoca
%     tempo_trascorso = toc;
%     tempi_epoca(epoca) = tempo_trascorso;
% 
%     % Estraiamo il valore numerico della loss dal dlarray per poterlo stampare a schermo
%     loss_val = extractdata(loss);
% 
%     disp(['Epoca ', num2str(epoca), '/', num2str(numEpochs), ' completata in ', num2str(tempo_trascorso), ' secondi. Loss: ', num2str(loss_val)]);
% end
% 
% % 5. Consuntivazione delle Prestazioni
% tempo_medio_sec = mean(tempi_epoca);
% tempo_medio_min = tempo_medio_sec / 60;
% 
% disp('--- TEST CPU COMPLETATO ---');
% disp(['Tempo medio per singola epoca su Mac M1: ', num2str(tempo_medio_min), ' minuti.']);
% 
% 
% --------- LOOP DI ADDESTRAMENTO OTTIMIZZATO (MINI-BATCH) --------------

disp('Inizio del training ottimizzato con Mini-Batch su CPU...');

numEpochs = 3; 
learningRate = 1e-4;

% 1. Impostiamo la dimensione del lotto (Batch Size)
% 16 è un buon compromesso per testare la vettorizzazione senza saturare la RAM
miniBatchSize = 16; 

% Diciamo al datastore di leggere le immagini a gruppi di 16 anziché singolarmente
imds.ReadSize = miniBatchSize;

trailingAvg = [];
trailingSqAvg = [];
tempi_epoca = zeros(1, numEpochs);

% 2. Loop di Addestramento
for epoca = 1:numEpochs
    reset(imds);
    tic;
    
    while hasdata(imds)
        % Leggiamo un intero lotto. MATLAB restituisce un "cell array" contenente 16 immagini
        batch_dati = read(imds);
        dim_batch_corrente = numel(batch_dati); % L'ultimo batch potrebbe avere meno di 16 immagini
        
        % Inizializziamo le matrici 4D per contenere l'intero batch
        % Dimensioni: [Altezza (64), Larghezza (64), Canali (3 o 1), Numero Immagini nel batch]
        batch_x_t = zeros(64, 64, 3, dim_batch_corrente);
        batch_rumore_reale = zeros(64, 64, 3, dim_batch_corrente);
        batch_time_step = zeros(64, 64, 1, dim_batch_corrente);
        
        % Prepariamo matematicamente ogni immagine del lotto
        for i = 1:dim_batch_corrente
            img_corrente = batch_dati{i};
            
            % Scegliamo un istante t indipendente per ogni immagine nel lotto
            t_random = randi(numTimeSteps);
            
            % Generiamo il rumore e l'immagine corrotta
            [img_corrotta, rumore_reale] = forward_diffusion(img_corrente, t_random, alpha_bar);
            
            % Inseriamo i risultati nello "strato" corrispondente della matrice 4D
            batch_x_t(:,:,:,i) = img_corrotta;
            batch_rumore_reale(:,:,:,i) = rumore_reale;
            
            t_normalizzato = t_random / numTimeSteps;
            batch_time_step(:,:,1,i) = repmat(t_normalizzato, [64, 64, 1]);
        end
        
        % 3. Vettorizzazione: Convertiamo il pacchetto completo in dlarray
        % La lettera 'B' nell'etichetta 'SSCB' ora vale 16. La rete capirà automaticamente 
        % di dover processare le 16 immagini in parallelo.
        x_t_dl = dlarray(batch_x_t, 'SSCB');
        rumore_reale_dl = dlarray(batch_rumore_reale, 'SSCB');
        time_step_matrix_dl = dlarray(batch_time_step, 'SSCB');
        
        % Calcolo Loss e Gradienti per TUTTO il batch in un colpo solo
        [loss, gradienti] = dlfeval(@modelLoss, net, x_t_dl, rumore_reale_dl, time_step_matrix_dl);
        
        % Aggiornamento dei pesi una volta per batch (più stabile e veloce)
        [net, trailingAvg, trailingSqAvg] = adamupdate(net, gradienti, trailingAvg, trailingSqAvg, epoca, learningRate);
    end
    
    tempo_trascorso = toc;
    tempi_epoca(epoca) = tempo_trascorso;
    loss_val = extractdata(loss);
    
    disp(['Epoca ', num2str(epoca), '/', num2str(numEpochs), ' completata in ', num2str(tempo_trascorso), ' secondi. Loss: ', num2str(loss_val)]);
end

% 4. Consuntivazione delle Prestazioni
tempo_medio_sec = mean(tempi_epoca);
tempo_medio_min = tempo_medio_sec / 60;

disp('--- TEST CPU CON BATCHING COMPLETATO ---');
disp(['Nuovo tempo medio per singola epoca su Mac M1: ', num2str(tempo_medio_min), ' minuti.']);




% ----------------- REVERSE DIFFUSION E INFERENZA ------------------------

disp('Inizio generazione di nuove immagini (Reverse Process)...');

% 1. Partiamo da una matrice di puro rumore gaussiano
immagine_generata = randn([64 64 3]);

% Prepariamo la figura per visualizzare il processo di "pulizia"
figure('Name', 'Reverse Diffusion (Generazione)', 'Position', [150, 150, 800, 250]);

% Mostriamo il rumore di partenza (Step T=200)
subplot(1, 4, 1);
imshow((immagine_generata + 1) / 2);
title(['Step T=', num2str(numTimeSteps), ' (Rumore)']);

step_visivi = [150, 50, 1];
indice_plot = 2;

% 2. Ciclo inverso: partiamo da T e scendiamo a 1
for t = numTimeSteps:-1:1
    % Creiamo la matrice del time step per la rete
    t_normalizzato = t / numTimeSteps;
    time_step_matrix = repmat(t_normalizzato, [64, 64, 1]);

    % Convertiamo nel formato richiesto dal Deep Learning Toolbox
    img_dl = dlarray(immagine_generata, 'SSCB');
    t_matrix_dl = dlarray(time_step_matrix, 'SSCB');

    % 3. Chiediamo alla U-Net di predire il rumore presente in questo step
    rumore_predetto = predict(net, cat(3, img_dl, t_matrix_dl));
    rumore_predetto_mat = extractdata(rumore_predetto);

    % 4. Applichiamo la formula matematica del Reverse Process per togliere il rumore
    alpha_t = alpha(t);
    alpha_bar_t = alpha_bar(t);

    % Sottraiamo la porzione di rumore predetta dalla rete
    immagine_generata = (1 / sqrt(alpha_t)) * (immagine_generata - ((1 - alpha_t) / sqrt(1 - alpha_bar_t)) * rumore_predetto_mat);

    % Aggiungiamo una piccola quantità di rumore random per stabilità matematica (tranne a t=1)
    if t > 1
        z = randn(size(immagine_generata));
        sigma_t = sqrt(beta(t)); 
        immagine_generata = immagine_generata + sigma_t * z;
    end

    % 5. Salviamo alcuni frame intermedi per vedere l'immagine che emerge dal rumore
    if ismember(t, step_visivi)
        subplot(1, 4, indice_plot);

        % Riportiamo i valori nel range [0, 1] per la visualizzazione
        img_show = (immagine_generata + 1) / 2;

        % Forziamo i pixel nei limiti per evitare artefatti grafici
        img_show(img_show < 0) = 0;
        img_show(img_show > 1) = 1;

        imshow(img_show);
        title(['Step T=', num2str(t)]);
        indice_plot = indice_plot + 1;
    end
end

disp('Generazione completata! Pipeline operativa al 100%.');








% ---------------------------- FUNCTIONS: --------------------------------
% funzione di foward diffusion
function [x_t, rumore] = forward_diffusion(x_0, t, alpha_bar)
    % Generiamo il rumore gaussiano puro (epsilon) delle stesse dimensioni dell'immagine
    rumore = randn(size(x_0));
    
    % Estraiamo il valore di alpha_bar al time step specifico 't'
    alpha_bar_t = alpha_bar(t);
    
    % Applichiamo l'equazione del Forward Process
    x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * rumore;
end

% funzione per calcolare MSE e pesi di training
function [loss, gradienti] = modelLoss(net, x_t, rumore_reale, time_step_matrix)
    % 1. Concateniamo l'immagine rumorosa (3 canali) con il time step (1 canale)
    % per creare l'input a 4 canali richiesto dalla nostra U-Net.
    input_net = cat(3, x_t, time_step_matrix);
    
    % 2. Chiediamo alla rete di predire il rumore (Forward pass)
    rumore_predetto = forward(net, input_net);
    
    % 3. Calcoliamo la Loss MSE: differenza quadratica media tra rumore predetto e reale
    % Questa è la formula L_MSE del tuo report
    loss = mse(rumore_predetto, rumore_reale);
    
    % 4. Calcoliamo i gradienti per far "imparare" la rete (Backpropagation)
    gradienti = dlgradient(loss, net.Learnables);
end