# nice nohup python3.7 -u latent_extract.py >> ./out/latent_extract.out &

import sys
sys.path.append('/NVME/decrypted/scratch/olga/RETFound_MAE')
import glob
import pickle
import pandas as pd
import torch
import models_vit
from util.pos_embed import interpolate_pos_embed
from PIL import Image
from torchvision import transforms
from timm.models.layers import trunc_normal_
import datetime
import config as cfg


## Get list of images to process from annotation file
def get_img_list(img_list_path):
    df = pd.read_csv(img_list_path, header=None)
    print('number of images:', len(df))
    print(df[0].head())
    return df[0].tolist()


## Extract latent features from images
def img_latent_extract(ckpt_dir, img_list_path, n_classes, pretrained=True):
    # setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    # call the model
    model = models_vit.__dict__['vit_large_patch16'](
        num_classes=n_classes,
        drop_path_rate=0.2,
        global_pool=True,
    )
    model = model.to(device)

    # load weights
    checkpoint = torch.load(ckpt_dir, map_location='cpu')
    checkpoint_model = checkpoint['model']
    if pretrained: # do this only when using pretrained weights
        state_dict = model.state_dict()
        for k in ['head.weight', 'head.bias']:
            if k in checkpoint_model and checkpoint_model[k].shape != state_dict[k].shape:
                print(f"Removing key {k} from pretrained checkpoint")
                del checkpoint_model[k]

    # interpolate position embedding
    interpolate_pos_embed(model, checkpoint_model)

    # load weights to model
    if pretrained:
        msg = model.load_state_dict(checkpoint_model, strict=False)
        assert set(msg.missing_keys) == {'head.weight', 'head.bias', 'fc_norm.weight', 'fc_norm.bias'}
        # manually initialize fc layer
        trunc_normal_(model.head.weight, std=2e-5)
    else: # when using finetuned weights
        model.load_state_dict(checkpoint_model)

    # set model to evaluation mode
    model.eval()

    # extract latents
    dctlp = {}
    img_list = get_img_list(img_list_path)
    p = transforms.Compose([transforms.Resize((224,224)),
                            transforms.ToTensor(), # rescales RGB values in [0, 255] to [0, 1]
                            transforms.Normalize(mean=[0.485, 0.456, 0.406], # Imagenet mean and std
                                                 std=[0.229, 0.224, 0.225])])
    for i in img_list:
        try:
            img_dir = glob.glob(cfg.cfi_data_dir+'**/'+i, recursive=True)[0]
            # load image
            X = Image.open(img_dir)
            # resize, convert to tensor, normalize to imagenet stats
            X = p(X).to(device)
            # get latent features
            with torch.no_grad():
                features = model.forward_features(X[None,:]) # added batch dimension
            dctlp[i] = features.cpu().detach().numpy()

        except Exception as e:
            print(e)
        
    return dctlp #torch.squeeze(features) # remove batch dimension


## Save pickle file(s) with latents (one file per checkpoint)
def make_latent_file(ckpt_dict):
    for ckpt, params in ckpt_dict.items():
        print('extracting latent space from', ckpt, 'checkpoints')
        if ckpt.startswith('pretrained'):
            latent_dict = img_latent_extract(params[0], params[1], params[2], pretrained=True)
        else:
            latent_dict = img_latent_extract(params[0], params[1], params[2], pretrained=False)
        # pickle
        with open(cfg.latent_dir+ckpt+'_latent.pkl', 'wb') as fp:
            pickle.dump(latent_dict, fp)
        print('latent space saved to', cfg.latent_dir)


## Run
if __name__ == '__main__':
    print('\nStart:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    # required ckpt_dict format: {'ckpt_name': [ckpt_path, img_list_path, n_classes]}
    ckpt_dict = {'age_50ep_both_model1':
                ['/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/both/fold1/checkpoint-best.pth',
                '/NVME/decrypted/scratch/olga/data/retinal-age/old_eid_age_qc.csv',
                1],
                'age_50ep_both_model2':
                ['/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/both/fold2/checkpoint-best.pth',
                '/NVME/decrypted/scratch/olga/data/retinal-age/old_eid_age_qc.csv',
                1],
                'age_50ep_both_model3':
                ['/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/both/fold3/checkpoint-best.pth',
                '/NVME/decrypted/scratch/olga/data/retinal-age/old_eid_age_qc.csv',
                1],
                'age_50ep_both_model4':
                ['/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/both/fold4/checkpoint-best.pth',
                '/NVME/decrypted/scratch/olga/data/retinal-age/old_eid_age_qc.csv',
                1],
                'age_50ep_both_model5':
                ['/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_50ep/both/fold5/checkpoint-best.pth',
                '/NVME/decrypted/scratch/olga/data/retinal-age/old_eid_age_qc.csv',
                1]
                }
    print(ckpt_dict)

    make_latent_file(ckpt_dict)

    print('End:', datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), '\n')
