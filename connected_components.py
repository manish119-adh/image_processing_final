
from PIL import Image, ImageDraw
import numpy as np
import distinctipy as dip
def load_binary_image(path):
    
    img = Image.open(path).convert('1') # load as binary image
    img = np.array(img, dtype=np.uint8)
    # use black as foreground and white as background
    # by inverting the pixels
    return 1 - img

def second_pass(components, equivalent):
    # second pass the image
    
    for i in range(len(components)):
        for j in range(len(components[i])):
            if components[i][j]:
                components[i][j] = equivalent[int(components[i][j])]
    
def merge_components(equivalency, equivalent_classes, *classes):
    # merge two component equivalency classes
    all_classes = set([equivalency[cls] for cls in classes])
    if len(all_classes) <= 1:
        return # nothing to do

    all_class = [equivalent_classes[cls] for cls in all_classes]
    # merge both claasses by updating their equivalency
    for cls in all_classes:
        del equivalent_classes[cls]
    
    merged_class = min(all_classes)
    for cls in all_class:
        for mem in cls:
            equivalency[mem] = merged_class
    for i in range(1, len(all_class)):
        all_class[0].update(all_class[i])
    equivalent_classes[merged_class] = all_class[0]


def n4algorithm(image):
    # use RGB values as uint32 image
    components = np.zeros(image.shape, dtype=np.uint32)
    equivalent = {} # equivalent maps
    equivalent_classes = {}
    counter = 0
    def get_comp(i,j):
        if i<0 or j < 0:
            return 0
        else:
            return int(components[i][j])
    
    for i in range(len(image)):
        for j in range(len(image[i])):
            if not image[i][j]:
                components[i][j] = 0 # not a component
            else:
                
                # if it has any neighbouring component
                if get_comp(i-1,j) or get_comp(i, j-1):
                    if (not min(get_comp(i-1, j), get_comp(i, j-1))) or get_comp(i-1, j) == get_comp(i, j-1):
                        # if one of them is zero 
                        # or they are equal components set to the non-zero value
                        components[i][j] = max(get_comp(i-1, j), get_comp(i, j-1))
                    else:
                        # otherwise merge components
                        min_comp = min(get_comp(i-1, j), get_comp(i, j-1))
                        components[i][j] = min_comp
                        merge_components(equivalent, equivalent_classes, get_comp(i-1, j), get_comp(i, j-1))

                    

                else:
                    # no neighbour forground pixel so start new component
                    counter += 1
                    equivalent[counter] = counter
                    # single element equivalent classes
                    equivalent_classes[counter] = {counter}
                    components[i][j] = counter
    print(equivalent)

    second_pass(components, equivalent)
    return components




def n8algorithm(image):
    # similarb to n4 algorithm but check
    # upper 3 and left pixels instead of just top and left
    components = np.zeros(image.shape, dtype=np.uint32)
    equivalent = {} # equivalent maps
    equivalent_classes = {}
    counter = 0
    total_size = image.shape[0] * image.shape[1]
    print(f"total size={total_size}")
    def get_comp(i,j):
        if i<0 or j < 0:
            return 0
        else:
            return int(components[i][j])

    for i in range(len(image)):
        for j in range(len(image[i])):
            if not image[i][j]:
                components[i][j] = 0 # not a component
            else:
                # check if any of the upper three and left pixels have have components
                neighbour_components = []
                check = [(-1,-1),(-1,0),(-1,1),(0,-1)]
                min_val, min_equiv = total_size + 3, total_size + 3
                for (di, dj) in check:
                    ni,nj = i+di, j+dj
                    
                    if get_comp(ni, nj):
                        # make sure it is a valid pixel and a component
                        min_val = min(min_val, get_comp(ni, nj))
                        neighbour_components.append(get_comp(ni,nj))
                if len(neighbour_components):
                    # merge all and assign it to minimum pixel
                    components[i][j] = min_val
                    merge_components(equivalent, equivalent_classes, *neighbour_components)

                else:
                    # start a new component if it is isolated
                    counter += 1
                    equivalent[counter] = counter
                    equivalent_classes[counter] = {counter}
                    components[i][j] = counter
    print(equivalent)
    second_pass(components, equivalent)
    return components

def get_boxes(components):
    # Returns boxes, centroids and number of pixels of each component
    boxes = {}
    for i in range(len(components)):
        for j in range(len(components[i])):
            if components[i][j]:
                if components[i][j] not in boxes:
                    boxes[components[i][j]] = ((i,j, i,j), (i, j), 1)
                else:
                    ((i1_,j1_,i2_,j2_), (ci, cj), n_pixels) = boxes[components[i][j]]
                    boxes[components[i][j]] = ((min(i,i1_), min(j, j1_), max(i,i2_), max(j,j2_)), ((ci * n_pixels + i)/(n_pixels + 1), (cj * n_pixels + j)/(n_pixels + 1)), n_pixels + 1)
    return boxes






def color_coded_output(components, boxes):
    # get number of components
    cmps = {}
    for i in range(len(components)):
        for j in range(len(components[i])):
            if components[i][j]:
                # add to set of components
                cmps[components[i][j]] = 0
    # assign a color from color assigning library
    # called distinctpy which gives rgb color as distict as possible
    colors = dip.get_colors(len(cmps) + 1)
    box_color = dip.get_rgb256(colors[0])
    comps = set(cmps.keys())
    for (comp, color) in zip(comps, colors[1:]):
        cmps[comp] = np.array(list(dip.get_rgb256(color)))
    # generate a RGB image for components with assigned colors
    (h, w) = components.shape
    color_image = np.zeros(shape=(h, w, 3), dtype=np.uint8)
    white = np.array([255, 255, 255])
    for i in range(len(components)):
        for j in range(len(components[i])):
            if not components[i][j]:
                # white background
                color_image[i][j] = white
            else:
                color_image[i][j] = cmps[components[i][j]]
    
    # draw boxes around each connected component
    image = Image.fromarray(color_image)
    rectdraw = ImageDraw.Draw(image)

# Define the rectangle coordinates (top-left and bottom-right)
# (x0, y0), (x1, y1)

    for cmp in boxes:
        (i1,j1,i2,j2) = boxes[cmp]
        # note that unlike we, the image takes horizontal (j) compoient
        rectdraw.rectangle([(j1-1,i1-1),(j2+1,i2+1)], outline = box_color,width=1)


    return image

def save_image(img, filename, img_type='png'):
    img = Image.fromarray(img)
    img.save(f"{filename}.{img_type}", img_type)

if __name__ == "__main__":
    img = load_binary_image("images/isri_5d.bmp")
    compn4 = n4algorithm(img)
    compn8 = n8algorithm(img)
    isrin4 = color_coded_output(compn4, get_boxes(compn4))
    isrin8 = color_coded_output(compn8, get_boxes(compn8))
    img = load_binary_image("images/skull-1.bmp")
    compn4 = n4algorithm(img)
    compn8 = n8algorithm(img)
    skulln4 = color_coded_output(compn4, get_boxes(compn4))
    skulln8 = color_coded_output(compn8, get_boxes(compn8))
    isrin4.save("output/isrin4.png", "png")
    isrin8.save("output/isrin8.png", "png")
    skulln4.save("output/skull4.png", "png")
    skulln8.save("output/skulln8.png", "png")
    # save images







    




                    



