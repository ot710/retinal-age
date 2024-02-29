# nice nohup python3.7 -u latent_extract.py >> ./out/latent_extract.out &

import sys
sys.path.append('/NVME/decrypted/scratch/olga/RETFound_MAE')
import glob
import pickle
import torch
import models_vit
from util.pos_embed import interpolate_pos_embed
from PIL import Image
from torchvision import transforms
from timm.models.layers import trunc_normal_
from datetime import datetime


## Get list of image files in folder (and its sub-folders)
def get_img_list(data_dir):
    return [file.split('/')[-1] for file in glob.glob(data_dir+'**/*.png', recursive=True)]


## Extract latent features from images
def img_latent_extract(ckpt_dir, img_base_dir, retfound_img_dir, num_classes, pretrained=True):
    # setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)

    # call the model
    model = models_vit.__dict__['vit_large_patch16'](
        num_classes=num_classes,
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
    img_list = get_img_list(retfound_img_dir)
    p = transforms.Compose([transforms.Resize((224,224))])
    convert_tensor = transforms.ToTensor()

    for i in img_list:
        try:
            img_dir = glob.glob(img_base_dir+'**/'+i, recursive=True)[0]
            # load image
            X = Image.open(img_dir)
            # resize
            X = p(X)
            # convert to tensor
            X = convert_tensor(X).to(device)
            # get latent features
            with torch.no_grad():
                features = model.forward_features(X[None,:]) # added batch dimension
            id = i#.split('_')[0]
            dctlp[id] = features.cpu().detach().numpy()

        except Exception as e:
            print(e)
        
    return dctlp #torch.squeeze(features) # remove batch dimension


## Save pickle file(s) with latents (one file per checkpoint)
def make_latent_file(ckpt_dict, retfound_img_dir, out_dir):
    for ckpt, dir in ckpt_dict.items():
        print('extracting latent space from', ckpt, 'checkpoints')
        if ckpt.startswith('pretrained'):
            latent_dict = img_latent_extract(dir[0], dir[1], retfound_img_dir, 5, pretrained=True)
        else:
            latent_dict = img_latent_extract(dir[0], dir[1], retfound_img_dir, 5, pretrained=False)
        # pickle
        with open(out_dir+ckpt+'_latent.pkl', 'wb') as fp:
            pickle.dump(latent_dict, fp)
        print('latent space saved to', out_dir)


## Run
# ckpt_dict format: {'ckpt_name': [ckpt_dir, img_dir]} (what ckpt applied to what images)
ckpt_dict = {'age_cls_50ep': 
             ['/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/age_cls_50ep/checkpoint-best.pth',
              '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/ukb_data/']
             }
# where to look for list of images to process
retfound_img_dir = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/ukb_data/'
# where to save pkl files with latents
out_dir = '/NVME/decrypted/scratch/olga/retinal-age/from-images/retfound/finetune_ukb/'

start = datetime.now()
print(start.strftime('%d/%m/%Y %H:%M:%S'))
print(ckpt_dict)

make_latent_file(ckpt_dict, retfound_img_dir, out_dir)

end = datetime.now()
print(end.strftime('%d/%m/%Y %H:%M:%S'))
print('END OF SCRIPT')
print('\n')
