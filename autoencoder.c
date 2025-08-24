#include "raylib.h"
#include "raymath.h"
#define RAYGUI_IMPLEMENTATION
#include "raygui.h"
#include "rlgl.h"

#include <assert.h>

//----------------------------------------------------------------------------------
// Extra Mathematics
//----------------------------------------------------------------------------------

// Puts the quaternion in the hemisphere closest to the identity
static inline Quaternion QuaternionAbsolute(Quaternion q)
{
    if (q.w < 0.0f)
    {
        q.x = -q.x;
        q.y = -q.y;
        q.z = -q.z;
        q.w = -q.w;
    }

    return q;
}

// Quaternion exponent, log, and angle axis functions (see: https://theorangeduck.com/page/exponential-map-angle-axis-angular-velocity)

static inline Quaternion QuaternionExp(Vector3 v)
{
    float halfangle = sqrtf(v.x*v.x + v.y*v.y + v.z*v.z);

    if (halfangle < 1e-4f)
    {
        return QuaternionNormalize((Quaternion){ v.x, v.y, v.z, 1.0f });
    }
    else
    {
        float c = cosf(halfangle);
        float s = sinf(halfangle) / halfangle;
        return (Quaternion){ s * v.x, s * v.y, s * v.z, c };
    }
}

static inline Vector3 QuaternionLog(Quaternion q)
{
    float length = sqrtf(q.x*q.x + q.y*q.y + q.z*q.z);

    if (length < 1e-8f)
    {
        return (Vector3){ q.x, q.y, q.z };
    }
    else
    {
        float halfangle = atan2f(length, q.w);
        return Vector3Scale((Vector3){ q.x, q.y, q.z }, halfangle / length);
    }
}

static inline Vector3 QuaternionToScaledAngleAxis(Quaternion q)
{
    return Vector3Scale(QuaternionLog(q), 2.0f);
}

static inline Quaternion QuaternionFromScaledAngleAxis(Vector3 v)
{
    return QuaternionExp(Vector3Scale(v, 0.5f));
}

//----------------------------------------------------------------------------------
// Camera
//----------------------------------------------------------------------------------

// Basic Orbit Camera with simple controls
typedef struct {

    Camera3D cam3d;
    float azimuth;
    float altitude;
    float distance;
    Vector3 offset;

} OrbitCamera;

static inline void OrbitCameraInit(OrbitCamera* camera)
{
    memset(&camera->cam3d, 0, sizeof(Camera3D));
    camera->cam3d.position = (Vector3){ 2.0f, 3.0f, 5.0f };
    camera->cam3d.target = (Vector3){ -0.5f, 1.0f, 0.0f };
    camera->cam3d.up = (Vector3){ 0.0f, 1.0f, 0.0f };
    camera->cam3d.fovy = 45.0f;
    camera->cam3d.projection = CAMERA_PERSPECTIVE;

    camera->azimuth = 0.0f;
    camera->altitude = 0.4f;
    camera->distance = 4.0f;
    camera->offset = Vector3Zero();
}

static inline void OrbitCameraUpdate(
    OrbitCamera* camera,
    Vector3 target,
    float azimuthDelta,
    float altitudeDelta,
    float offsetDeltaX,
    float offsetDeltaY,
    float mouseWheel,
    float dt)
{
    camera->azimuth = camera->azimuth + 1.0f * dt * -azimuthDelta;
    camera->altitude = Clamp(camera->altitude + 1.0f * dt * altitudeDelta, 0.0, 0.4f * PI);
    camera->distance = Clamp(camera->distance +  20.0f * dt * -mouseWheel, 0.1f, 100.0f);
    
    Quaternion rotationAzimuth = QuaternionFromAxisAngle((Vector3){0, 1, 0}, camera->azimuth);
    Vector3 position = Vector3RotateByQuaternion((Vector3){0, 0, camera->distance}, rotationAzimuth);
    Vector3 axis = Vector3Normalize(Vector3CrossProduct(position, (Vector3){0, 1, 0}));

    Quaternion rotationAltitude = QuaternionFromAxisAngle(axis, camera->altitude);

    Vector3 localOffset = (Vector3){ dt * offsetDeltaX, dt * -offsetDeltaY, 0.0f };
    localOffset = Vector3RotateByQuaternion(localOffset, rotationAzimuth);

    camera->offset = Vector3Add(camera->offset, Vector3RotateByQuaternion(localOffset, rotationAltitude));

    Vector3 cameraTarget = Vector3Add(camera->offset, target);
    Vector3 eye = Vector3Add(cameraTarget, Vector3RotateByQuaternion(position, rotationAltitude));

    camera->cam3d.target = cameraTarget;
    camera->cam3d.position = eye;
}


//----------------------------------------------------------------------------------
// FeedForwardNetwork
//----------------------------------------------------------------------------------

typedef struct FeedForwardNetwork
{   
    float *inputMean;
    float *inputStd;
    float *outputMean;
    float *outputStd;
    
    int layerCount;
    int *inputSizes;
    int *outputSizes;
    float **weights;
    float **biases;
    
} FeedForwardNetwork;

FeedForwardNetwork LoadFeedForwardNetwork(const char* filename)
{
    FeedForwardNetwork nn;
    
    FILE* f = fopen(filename, "rb");
    assert(f != NULL);
    
    int inputMeanSize = 0;
    fread(&inputMeanSize, sizeof(int), 1, f);
    nn.inputMean = RL_CALLOC(inputMeanSize, sizeof(float));
    fread(nn.inputMean, sizeof(float), inputMeanSize, f);
    
    int inputStdSize = 0;
    fread(&inputStdSize, sizeof(int), 1, f);
    nn.inputStd = RL_CALLOC(inputStdSize, sizeof(float));
    fread(nn.inputStd, sizeof(float), inputStdSize, f);

    int outputMeanSize = 0;
    fread(&outputMeanSize, sizeof(int), 1, f);
    nn.outputMean = RL_CALLOC(outputMeanSize, sizeof(float));
    fread(nn.outputMean, sizeof(float), outputMeanSize, f);
    
    int outputStdSize = 0;
    fread(&outputStdSize, sizeof(int), 1, f);
    nn.outputStd = RL_CALLOC(outputStdSize, sizeof(float));
    fread(nn.outputStd, sizeof(float), outputStdSize, f);
    
    assert(inputMeanSize == inputStdSize);
    assert(outputMeanSize == outputStdSize);
    
    fread(&nn.layerCount, sizeof(int), 1, f);
    
    nn.inputSizes = RL_CALLOC(nn.layerCount, sizeof(int));
    nn.outputSizes = RL_CALLOC(nn.layerCount, sizeof(int));
    nn.weights = RL_CALLOC(nn.layerCount, sizeof(float*));
    nn.biases = RL_CALLOC(nn.layerCount, sizeof(float*));
    
    for (int i = 0; i < nn.layerCount; i++)
    {
        fread(&nn.inputSizes[i], sizeof(int), 1, f);
        fread(&nn.outputSizes[i], sizeof(int), 1, f);
        nn.weights[i] = RL_CALLOC(nn.inputSizes[i] * nn.outputSizes[i], sizeof(float));
        fread(nn.weights[i], sizeof(float), nn.inputSizes[i] * nn.outputSizes[i], f);
        
        int biasSize = 0;
        fread(&biasSize, sizeof(int), 1, f);
        nn.biases[i] = RL_CALLOC(biasSize, sizeof(float));
        fread(nn.biases[i], sizeof(float), biasSize, f);
        
        assert(biasSize == nn.outputSizes[i]);
    }
    
    assert(nn.inputSizes[0] == inputMeanSize);
    assert(nn.outputSizes[nn.layerCount - 1] == outputMeanSize);
    
    fclose(f);
    
    return nn;
}

void UnloadFeedForwardNetwork(FeedForwardNetwork nn)
{
    RL_FREE(nn.inputMean);
    RL_FREE(nn.inputStd);
    RL_FREE(nn.outputMean);
    RL_FREE(nn.outputStd);
    RL_FREE(nn.inputSizes);
    RL_FREE(nn.outputSizes);
    for (int i = 0; i < nn.layerCount; i++)
    {
        RL_FREE(nn.weights[i]);
        RL_FREE(nn.biases[i]);
    }
    RL_FREE(nn.weights);
    RL_FREE(nn.biases);
}

int FeedForwardNetworkInputSize(FeedForwardNetwork network)
{
    return network.inputSizes[0];
}

int FeedForwardNetworkOutputSize(FeedForwardNetwork network)
{
    return network.outputSizes[network.layerCount - 1];
}

typedef struct
{
    float* front;
    float* back;
    
} FeedForwardInference;

FeedForwardInference LoadFeedForwardInference(FeedForwardNetwork network)
{    
    int size = 0;
    
    for (int i = 0; i < network.layerCount; i++)
    {
        size = network.inputSizes[i] > size ? network.inputSizes[i] : size;
        size = network.outputSizes[i] > size ? network.outputSizes[i] : size;
    }
    
    FeedForwardInference inference;
    inference.front = RL_CALLOC(size, sizeof(float));
    inference.back = RL_CALLOC(size, sizeof(float));
    
    return inference;
}

void UnloadFeedForwardInference(FeedForwardInference inference)
{
    RL_FREE(inference.front);
    RL_FREE(inference.back);
}

float* FeedForwardInferenceInputBuffer(
    FeedForwardInference inference,
    FeedForwardNetwork network)
{
    return inference.front;
}

float* FeedForwardInferenceOutputBuffer(
    FeedForwardInference inference,
    FeedForwardNetwork network)
{
    return network.layerCount % 2 == 0 ? inference.front : inference.back;
}

static inline void FeedForwardInferenceLayerNormalize(
    float* output,
    const float* mean,
    const float* std,
    int size)
{
    for (int i = 0; i < size; i++)
    {
        output[i] = (output[i] - mean[i]) / std[i];
    }
}

static inline void FeedForwardInferenceLayerDenormalize(
    float* output,
    const float* mean,
    const float* std,
    int size)
{
    for (int i = 0; i < size; i++)
    {
        output[i] = output[i] * std[i] + mean[i];
    }
}

static inline void FeedForwardInferenceLayerLinear(
    float* output,
    const float* input,
    const float* weights,
    const float* biases,
    int outputSize,
    int inputSize)
{
    for (int j = 0; j < outputSize; j++)
    {
        output[j] = biases[j];
    }
    
    for (int i = 0; i < inputSize; i++)
    {
        if (input[i] != 0.0f)
        {
            for (int j = 0; j < outputSize; j++)
            {
                output[j] += input[i] * weights[i * outputSize + j];
            }
        }
    }
}

static inline void FeedForwardInferenceLayerELU(float* output, int size)
{
    for (int i = 0; i < size; i++)
    {
        output[i] = output[i] > 0.0f ? output[i] : expf(output[i]) - 1.0f;
    }
}

void FeedForwardInferenceEvaluate(
    FeedForwardInference inference,
    FeedForwardNetwork network)
{
    FeedForwardInferenceLayerNormalize(
        FeedForwardInferenceInputBuffer(inference, network),
        network.inputMean,
        network.inputStd,
        FeedForwardNetworkInputSize(network));    

    for (int i = 0; i < network.layerCount; i++)
    {
        float* layerOutput = i % 2 == 0 ? inference.back : inference.front;
        float* layerInput = i % 2 == 0 ? inference.front : inference.back;
        
        FeedForwardInferenceLayerLinear(
            layerOutput,
            layerInput,
            network.weights[i],
            network.biases[i],
            network.outputSizes[i],
            network.inputSizes[i]);

        if (i != network.layerCount - 1)
        {
            FeedForwardInferenceLayerELU(
                layerOutput,
                network.outputSizes[i]);
        }
    }
    
    FeedForwardInferenceLayerDenormalize(
        FeedForwardInferenceOutputBuffer(inference, network),
        network.outputMean,
        network.outputStd,
        FeedForwardNetworkOutputSize(network));
}

//----------------------------------------------------------------------------------
// Shadow Maps
//----------------------------------------------------------------------------------

typedef struct
{
    Vector3 target;
    Vector3 position;
    Vector3 up;
    double width;
    double height;
    double near;
    double far;
    
} ShadowLight;

RenderTexture2D LoadShadowMap(int width, int height)
{
    RenderTexture2D target = { 0 };
    target.id = rlLoadFramebuffer();
    target.texture.width = width;
    target.texture.height = height;
    assert(target.id);
    
    rlEnableFramebuffer(target.id);

    target.depth.id = rlLoadTextureDepth(width, height, false);
    target.depth.width = width;
    target.depth.height = height;
    target.depth.format = 19;       //DEPTH_COMPONENT_24BIT?
    target.depth.mipmaps = 1;
    rlFramebufferAttach(target.id, target.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0);
    assert(rlFramebufferComplete(target.id));

    rlDisableFramebuffer();

    return target;
}

void UnloadShadowMap(RenderTexture2D target)
{
    if (target.id > 0)
    {
        rlUnloadFramebuffer(target.id);
    }
}

void BeginShadowMap(RenderTexture2D target, ShadowLight shadowLight)
{
    BeginTextureMode(target);
    ClearBackground(WHITE);
    
    rlDrawRenderBatchActive();      // Update and draw internal render batch

    rlMatrixMode(RL_PROJECTION);    // Switch to projection matrix
    rlPushMatrix();                 // Save previous matrix, which contains the settings for the 2d ortho projection
    rlLoadIdentity();               // Reset current matrix (projection)

    rlOrtho(
        -shadowLight.width/2, shadowLight.width/2, 
        -shadowLight.height/2, shadowLight.height/2, 
        shadowLight.near, shadowLight.far);

    rlMatrixMode(RL_MODELVIEW);     // Switch back to modelview matrix
    rlLoadIdentity();               // Reset current matrix (modelview)

    // Setup Camera view
    Matrix matView = MatrixLookAt(shadowLight.position, shadowLight.target, shadowLight.up);
    rlMultMatrixf(MatrixToFloat(matView));      // Multiply modelview matrix by view matrix (camera)

    rlEnableDepthTest();            // Enable DEPTH_TEST for 3D    
}

void EndShadowMap()
{
    rlDrawRenderBatchActive();      // Update and draw internal render batch

    rlMatrixMode(RL_PROJECTION);    // Switch to projection matrix
    rlPopMatrix();                  // Restore previous matrix (projection) from matrix stack

    rlMatrixMode(RL_MODELVIEW);     // Switch back to modelview matrix
    rlLoadIdentity();               // Reset current matrix (modelview)

    rlDisableDepthTest();           // Disable DEPTH_TEST for 2D

    EndTextureMode();
}

void SetShaderValueShadowMap(Shader shader, int locIndex, RenderTexture2D target)
{
    if (locIndex > -1)
    {
        rlEnableShader(shader.id);
        int slot = 10; // Can be anything 0 to 15, but 0 will probably be taken up
        rlActiveTextureSlot(slot);
        rlEnableTexture(target.depth.id);
        rlSetUniform(locIndex, &slot, SHADER_UNIFORM_INT, 1);
    }
}

//----------------------------------------------------------------------------------
// GBuffer
//----------------------------------------------------------------------------------

typedef struct
{
    unsigned int id;        // OpenGL framebuffer object id
    Texture color;          // Color buffer attachment texture
    Texture normal;         // Normal buffer attachment texture
    Texture depth;          // Depth buffer attachment texture
    
} GBuffer;

GBuffer LoadGBuffer(int width, int height)
{
    GBuffer target = { 0 };
    target.id = rlLoadFramebuffer();
    assert(target.id);
    
    rlEnableFramebuffer(target.id);

    target.color.id = rlLoadTexture(NULL, width, height, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8, 1);
    target.color.width = width;
    target.color.height = height;
    target.color.format = PIXELFORMAT_UNCOMPRESSED_R8G8B8A8;
    target.color.mipmaps = 1;
    rlFramebufferAttach(target.id, target.color.id, RL_ATTACHMENT_COLOR_CHANNEL0, RL_ATTACHMENT_TEXTURE2D, 0);
    
    target.normal.id = rlLoadTexture(NULL, width, height, PIXELFORMAT_UNCOMPRESSED_R16G16B16A16, 1);
    target.normal.width = width;
    target.normal.height = height;
    target.normal.format = PIXELFORMAT_UNCOMPRESSED_R16G16B16A16;
    target.normal.mipmaps = 1;
    rlFramebufferAttach(target.id, target.normal.id, RL_ATTACHMENT_COLOR_CHANNEL1, RL_ATTACHMENT_TEXTURE2D, 0);
    
    target.depth.id = rlLoadTextureDepth(width, height, false);
    target.depth.width = width;
    target.depth.height = height;
    target.depth.format = 19;       //DEPTH_COMPONENT_24BIT?
    target.depth.mipmaps = 1;
    rlFramebufferAttach(target.id, target.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_TEXTURE2D, 0);

    assert(rlFramebufferComplete(target.id));

    rlDisableFramebuffer();

    return target;
}

void UnloadGBuffer(GBuffer target)
{
    if (target.id > 0)
    {
        rlUnloadFramebuffer(target.id);
    }
}

void BeginGBuffer(GBuffer target, Camera3D camera)
{
    rlDrawRenderBatchActive();      // Update and draw internal render batch

    rlEnableFramebuffer(target.id); // Enable render target
    rlActiveDrawBuffers(2);

    // Set viewport and RLGL internal framebuffer size
    rlViewport(0, 0, target.color.width, target.color.height);
    rlSetFramebufferWidth(target.color.width);
    rlSetFramebufferHeight(target.color.height);

    ClearBackground(BLACK);

    rlMatrixMode(RL_PROJECTION);    // Switch to projection matrix
    rlPushMatrix();                 // Save previous matrix, which contains the settings for the 2d ortho projection
    rlLoadIdentity();               // Reset current matrix (projection)

    float aspect = (float)target.color.width/(float)target.color.height;

    // NOTE: zNear and zFar values are important when computing depth buffer values
    if (camera.projection == CAMERA_PERSPECTIVE)
    {
        // Setup perspective projection
        double top = rlGetCullDistanceNear()*tan(camera.fovy*0.5*DEG2RAD);
        double right = top*aspect;

        rlFrustum(-right, right, -top, top, rlGetCullDistanceNear(), rlGetCullDistanceFar());
    }
    else if (camera.projection == CAMERA_ORTHOGRAPHIC)
    {
        // Setup orthographic projection
        double top = camera.fovy/2.0;
        double right = top*aspect;

        rlOrtho(-right, right, -top,top, rlGetCullDistanceNear(), rlGetCullDistanceFar());
    }

    rlMatrixMode(RL_MODELVIEW);     // Switch back to modelview matrix
    rlLoadIdentity();               // Reset current matrix (modelview)

    // Setup Camera view
    Matrix matView = MatrixLookAt(camera.position, camera.target, camera.up);
    rlMultMatrixf(MatrixToFloat(matView));      // Multiply modelview matrix by view matrix (camera)

    rlEnableDepthTest();            // Enable DEPTH_TEST for 3D
}

void EndGBuffer(int windowWidth, int windowHeight)
{
    rlDrawRenderBatchActive();      // Update and draw internal render batch
    
    rlDisableDepthTest();           // Disable DEPTH_TEST for 2D
    rlActiveDrawBuffers(1);
    rlDisableFramebuffer();         // Disable render target (fbo)

    rlMatrixMode(RL_PROJECTION);        // Switch to projection matrix
    rlPopMatrix();                  // Restore previous matrix (projection) from matrix stack
    rlLoadIdentity();                   // Reset current matrix (projection)
    rlOrtho(0, windowWidth, windowHeight, 0, 0.0f, 1.0f);

    rlMatrixMode(RL_MODELVIEW);         // Switch back to modelview matrix
    rlLoadIdentity();                   // Reset current matrix (modelview)
}

//----------------------------------------------------------------------------------
// Geno Character and Animation
//----------------------------------------------------------------------------------

Model LoadGenoModel(const char* fileName)
{
    Model model = { 0 };
    model.transform = MatrixIdentity();
  
    FILE* f = fopen(fileName, "rb");
    if (f == NULL)
    {
        TRACELOG(LOG_ERROR, "MODEL Unable to read skinned model file %s", fileName);
        return model;
    }
    
    model.materialCount = 1;
    model.materials = RL_CALLOC(model.materialCount, sizeof(Mesh));
    model.materials[0] = LoadMaterialDefault();

    model.meshCount = 1;
    model.meshes = RL_CALLOC(model.meshCount, sizeof(Mesh));
    model.meshMaterial = RL_CALLOC(model.meshCount, sizeof(Mesh));
    model.meshMaterial[0] = 0;

    fread(&model.meshes[0].vertexCount, sizeof(int), 1, f);
    fread(&model.meshes[0].triangleCount, sizeof(int), 1, f);
    fread(&model.boneCount, sizeof(int), 1, f);

    model.meshes[0].boneCount = model.boneCount;
    model.meshes[0].vertices = RL_CALLOC(model.meshes[0].vertexCount * 3, sizeof(float));
    model.meshes[0].texcoords = RL_CALLOC(model.meshes[0].vertexCount * 2, sizeof(float));
    model.meshes[0].normals = RL_CALLOC(model.meshes[0].vertexCount * 3, sizeof(float));
    model.meshes[0].boneIds = RL_CALLOC(model.meshes[0].vertexCount * 4, sizeof(unsigned char));
    model.meshes[0].boneWeights = RL_CALLOC(model.meshes[0].vertexCount * 4, sizeof(float));
    model.meshes[0].indices = RL_CALLOC(model.meshes[0].triangleCount * 3, sizeof(unsigned short));
    model.meshes[0].animVertices = RL_CALLOC(model.meshes[0].vertexCount * 3, sizeof(float));
    model.meshes[0].animNormals = RL_CALLOC(model.meshes[0].vertexCount * 3, sizeof(float));
    model.bones =  RL_CALLOC(model.boneCount, sizeof(BoneInfo));
    model.bindPose =  RL_CALLOC(model.boneCount, sizeof(Transform));
    
    fread(model.meshes[0].vertices, sizeof(float), model.meshes[0].vertexCount * 3, f);
    fread(model.meshes[0].texcoords, sizeof(float), model.meshes[0].vertexCount * 2, f);
    fread(model.meshes[0].normals, sizeof(float), model.meshes[0].vertexCount * 3, f);
    fread(model.meshes[0].boneIds, sizeof(unsigned char), model.meshes[0].vertexCount * 4, f);
    fread(model.meshes[0].boneWeights, sizeof(float), model.meshes[0].vertexCount * 4, f);
    fread(model.meshes[0].indices, sizeof(unsigned short), model.meshes[0].triangleCount * 3, f);
    memcpy(model.meshes[0].animVertices, model.meshes[0].vertices, sizeof(float) * model.meshes[0].vertexCount * 3);
    memcpy(model.meshes[0].animNormals, model.meshes[0].normals, sizeof(float) * model.meshes[0].vertexCount * 3);
    fread(model.bones, sizeof(BoneInfo), model.boneCount, f);
    fread(model.bindPose, sizeof(Transform), model.boneCount, f);
    fclose(f);
    
    model.meshes[0].boneMatrices = RL_CALLOC(model.boneCount, sizeof(Matrix));
    for (int i = 0; i < model.boneCount; i++)
    {
        model.meshes[0].boneMatrices[i] = MatrixIdentity();
    }
    
    UploadMesh(&model.meshes[0], true);
    
    return model;
}

ModelAnimation LoadGenoModelAnimation(const char* fileName)
{
    ModelAnimation animation = { 0 };
    
    FILE* f = fopen(fileName, "rb");
    if (f == NULL)
    {
        TRACELOG(LOG_ERROR, "MODEL ANIMATION Unable to read animation file %s", fileName);
        return animation;
    }
    
    fread(&animation.frameCount, sizeof(int), 1, f);
    fread(&animation.boneCount, sizeof(int), 1, f);
    
    animation.bones = RL_CALLOC(animation.boneCount, sizeof(BoneInfo));
    fread(animation.bones, sizeof(BoneInfo), animation.boneCount, f);        
    
    animation.framePoses = RL_CALLOC(animation.frameCount, sizeof(Transform*));
    for (int i = 0; i < animation.frameCount; i++)
    {
        animation.framePoses[i] = RL_CALLOC(animation.boneCount, sizeof(Transform));
        fread(animation.framePoses[i], sizeof(Transform), animation.boneCount, f);        
    }

    fclose(f);
    
    return animation;
}

ModelAnimation LoadEmptyModelAnimation(Model model)
{
    ModelAnimation animation = { 0 };
    animation.frameCount = 1;
    animation.boneCount = model.boneCount;
    
    animation.bones = RL_CALLOC(animation.boneCount, sizeof(BoneInfo));
    memcpy(animation.bones, model.bones, animation.boneCount * sizeof(BoneInfo));
    
    animation.framePoses = RL_CALLOC(animation.frameCount, sizeof(Transform*));
    for (int i = 0; i < animation.frameCount; i++)
    {
        animation.framePoses[i] = RL_CALLOC(animation.boneCount, sizeof(Transform));
        memcpy(animation.framePoses[i], model.bindPose, animation.boneCount * sizeof(Transform));
    }

    return animation;
}

//----------------------------------------------------------------------------------
// Model Transforms
//----------------------------------------------------------------------------------

typedef struct
{
    int frameCount;
    int boneCount;
    Transform* transforms;
    
} ModelTranforms;

ModelTranforms LoadModelTransforms(const char* fileName)
{
    ModelTranforms pose = { 0 };
    
    FILE* f = fopen(fileName, "rb");
    if (f == NULL)
    {
        TRACELOG(LOG_ERROR, "MODELTRANSFORMS Unable to read model transforms file %s", fileName);
        return pose;
    }
    
    fread(&pose.frameCount, sizeof(int), 1, f);
    fread(&pose.boneCount, sizeof(int), 1, f);
    
    pose.transforms = RL_CALLOC(pose.frameCount * pose.boneCount, sizeof(Transform));
    fread(pose.transforms, sizeof(Transform), pose.frameCount * pose.boneCount, f);
    fclose(f);

    return pose;
}

void UnloadModelTransforms(ModelTranforms pose)
{
    RL_FREE(pose.transforms);
}

//----------------------------------------------------------------------------------
// Model Pose
//----------------------------------------------------------------------------------

typedef struct
{
    int boneCount;
    Vector3* translations;
    Quaternion* rotations;
    Vector3* linearVelocities;
    Vector3* angularVelocities;
    
} ModelPose;

ModelPose LoadModelPose(int boneCount)
{
    ModelPose pose = { 0 };
    pose.boneCount = boneCount;
    pose.translations = RL_CALLOC(boneCount, sizeof(Vector3));
    pose.rotations = RL_CALLOC(boneCount, sizeof(Quaternion));
    pose.linearVelocities = RL_CALLOC(boneCount, sizeof(Vector3));
    pose.angularVelocities = RL_CALLOC(boneCount, sizeof(Vector3));
    
    return pose;
}

void UnloadModelPose(ModelPose pose)
{
    RL_FREE(pose.translations);
    RL_FREE(pose.rotations);
    RL_FREE(pose.linearVelocities);
    RL_FREE(pose.angularVelocities);
}

void ModelTransformsSampleLinear(ModelPose pose, ModelTranforms anim, float time, float deltatime)
{
    assert(pose.boneCount = anim.boneCount);
    
    int i0 = Clamp((int)(time / deltatime) + 0, 0, anim.frameCount - 1);
    int i1 = Clamp((int)(time / deltatime) + 1, 0, anim.frameCount - 1);
    float alpha = fmod(time / deltatime, 1.0);
    
    for (int boneId = 0; boneId < anim.boneCount; boneId++)
    {
        pose.translations[boneId] = Vector3Lerp(
            anim.transforms[i0 * anim.boneCount + boneId].translation,
            anim.transforms[i1 * anim.boneCount + boneId].translation,
            alpha);
        
        pose.rotations[boneId] = QuaternionSlerp(
            anim.transforms[i0 * anim.boneCount + boneId].rotation,
            anim.transforms[i1 * anim.boneCount + boneId].rotation,
            alpha);
        
        pose.linearVelocities[boneId] = Vector3Scale(Vector3Subtract(
            anim.transforms[i1 * anim.boneCount + boneId].translation,
            anim.transforms[i0 * anim.boneCount + boneId].translation), 1.0f / deltatime);
        
        pose.angularVelocities[boneId] = Vector3Scale(
            QuaternionToScaledAngleAxis(QuaternionAbsolute(QuaternionMultiply(
                anim.transforms[i1 * anim.boneCount + boneId].rotation, 
                QuaternionInvert(anim.transforms[i0 * anim.boneCount + boneId].rotation)))), 1.0f / deltatime);
    }
}

void ModelPoseCopy(ModelPose dst, ModelPose src)
{
    assert(dst.boneCount == src.boneCount);
    memcpy(dst.translations, src.translations, sizeof(Vector3) * dst.boneCount);
    memcpy(dst.rotations, src.rotations, sizeof(Quaternion) * dst.boneCount);
    memcpy(dst.linearVelocities, src.linearVelocities, sizeof(Vector3) * dst.boneCount);
    memcpy(dst.angularVelocities, src.angularVelocities, sizeof(Vector3) * dst.boneCount);
}

void ModelPoseForwardKinematics(ModelPose globalPose, ModelPose localPose, Model model)
{
    assert(globalPose.boneCount == localPose.boneCount);
    assert(globalPose.boneCount == model.boneCount);
    
    for (int boneId = 0; boneId < globalPose.boneCount; boneId++)
    {
        int parentId = model.bones[boneId].parent;
        
        if (parentId == -1)
        {
            globalPose.translations[boneId] = localPose.translations[boneId];
            globalPose.rotations[boneId] = localPose.rotations[boneId];
            globalPose.linearVelocities[boneId] = localPose.linearVelocities[boneId];
            globalPose.angularVelocities[boneId] = localPose.angularVelocities[boneId];
        }
        else
        {
            globalPose.translations[boneId] = 
                Vector3Add(
                    Vector3RotateByQuaternion(
                        localPose.translations[boneId],
                        globalPose.rotations[parentId]),
                    globalPose.translations[parentId]);
            
            globalPose.rotations[boneId] = 
                QuaternionMultiply(
                    globalPose.rotations[parentId],
                    localPose.rotations[boneId]);
            
            globalPose.linearVelocities[boneId] = Vector3Add(
                    Vector3Add(
                        Vector3RotateByQuaternion(
                            localPose.linearVelocities[boneId],
                            globalPose.rotations[parentId]),
                        Vector3CrossProduct(
                            globalPose.angularVelocities[parentId], 
                            Vector3RotateByQuaternion(
                                localPose.translations[boneId],
                                globalPose.rotations[parentId]))),
                    globalPose.linearVelocities[parentId]);
                
            globalPose.angularVelocities[boneId] = Vector3Add(
                    Vector3RotateByQuaternion(
                        localPose.angularVelocities[boneId],
                        globalPose.rotations[parentId]),
                    globalPose.angularVelocities[parentId]);            
        }
    }
}

void UpdateModelPose(Model model, ModelPose globalPose)
{
    assert(model.boneCount == globalPose.boneCount);
    
    for (int boneId = 0; boneId < globalPose.boneCount; boneId++)
    {
        Transform *bindTransform = &model.bindPose[boneId];
        Matrix bindMatrix = MatrixMultiply(MatrixMultiply(
            MatrixScale(bindTransform->scale.x, bindTransform->scale.y, bindTransform->scale.z),
            QuaternionToMatrix(bindTransform->rotation)),
            MatrixTranslate(bindTransform->translation.x, bindTransform->translation.y, bindTransform->translation.z));

        Vector3 targetTranslation = globalPose.translations[boneId];
        Quaternion targetRotation = globalPose.rotations[boneId];
        Matrix targetMatrix = MatrixMultiply(MatrixMultiply(
            MatrixScale(1.0f, 1.0f, 1.0f),
            QuaternionToMatrix(targetRotation)),
            MatrixTranslate(targetTranslation.x, targetTranslation.y, targetTranslation.z));

        model.meshes[0].boneMatrices[boneId] = MatrixMultiply(MatrixInvert(bindMatrix), targetMatrix);
    }
}

void ModelPoseWriteNetworkInput(float* buffer, ModelPose pose)
{
    int offset = 0;
    for (int boneId = 1; boneId < pose.boneCount; boneId++)
    {
        buffer[offset+0] = pose.translations[boneId].x;
        buffer[offset+1] = pose.translations[boneId].y;
        buffer[offset+2] = pose.translations[boneId].z;
        offset += 3;
    }

    for (int boneId = 1; boneId < pose.boneCount; boneId++)
    {
        Vector3 axis0 = Vector3RotateByQuaternion((Vector3){ 1.0f, 0.0f, 0.0f }, pose.rotations[boneId]);
        Vector3 axis1 = Vector3RotateByQuaternion((Vector3){ 0.0f, 1.0f, 0.0f }, pose.rotations[boneId]); 
        buffer[offset+0] = axis0.x;
        buffer[offset+1] = axis1.x;
        buffer[offset+2] = axis0.y;
        buffer[offset+3] = axis1.y;
        buffer[offset+4] = axis0.z;
        buffer[offset+5] = axis1.z;
        offset += 6;
    }
    
    for (int boneId = 1; boneId < pose.boneCount; boneId++)
    {
        buffer[offset+0] = pose.linearVelocities[boneId].x;
        buffer[offset+1] = pose.linearVelocities[boneId].y;
        buffer[offset+2] = pose.linearVelocities[boneId].z;
        offset += 3;
    }     

    for (int boneId = 1; boneId < pose.boneCount; boneId++)
    {
        buffer[offset+0] = pose.angularVelocities[boneId].x;
        buffer[offset+1] = pose.angularVelocities[boneId].y;
        buffer[offset+2] = pose.angularVelocities[boneId].z;
        offset += 3;
    }     
    
    Vector3 localRootLinearVelocity = Vector3RotateByQuaternion(pose.linearVelocities[0], QuaternionInvert(pose.rotations[0]));
    Vector3 localRootAngularVelocity = Vector3RotateByQuaternion(pose.angularVelocities[0], QuaternionInvert(pose.rotations[0]));
    
    buffer[offset+0] = localRootLinearVelocity.x;
    buffer[offset+1] = localRootLinearVelocity.y;
    buffer[offset+2] = localRootLinearVelocity.z;
    buffer[offset+3] = localRootAngularVelocity.x;
    buffer[offset+4] = localRootAngularVelocity.y;
    buffer[offset+5] = localRootAngularVelocity.z;
    offset += 6;
    
    assert(offset == (pose.boneCount - 1) * (3 + 6 + 3 + 3) + 6);
}

void ModelPoseReadNetworkOutput(float* buffer, ModelPose pose, Vector3 rootTranslation, Quaternion rootRotation)
{
    int offset = 0;
    for (int boneId = 1; boneId < pose.boneCount; boneId++)
    {
        pose.translations[boneId].x = buffer[offset+0];
        pose.translations[boneId].y = buffer[offset+1];
        pose.translations[boneId].z = buffer[offset+2];
        offset += 3;
    }

    for (int boneId = 1; boneId < pose.boneCount; boneId++)
    {
        Vector3 axis0 = (Vector3){ buffer[offset+0], buffer[offset+2], buffer[offset+4] };
        Vector3 axis1 = (Vector3){ buffer[offset+1], buffer[offset+3], buffer[offset+5] };
        
        Vector3 axis2 = Vector3Normalize(Vector3CrossProduct(axis0, axis1));
        axis1 = Vector3Normalize(Vector3CrossProduct(axis2, axis0));
        axis0 = Vector3Normalize(axis0);
        
        pose.rotations[boneId] = QuaternionFromMatrix((Matrix){
            axis0.x, axis1.x, axis2.x, 0.0f,
            axis0.y, axis1.y, axis2.y, 0.0f,
            axis0.z, axis1.z, axis2.z, 0.0f,
            0.0f,       0.0f,    0.0f, 1.0f,
        });
        
        offset += 6;
    }
    
    for (int boneId = 1; boneId < pose.boneCount; boneId++)
    {
        pose.linearVelocities[boneId].x = buffer[offset+0];
        pose.linearVelocities[boneId].y = buffer[offset+1];
        pose.linearVelocities[boneId].z = buffer[offset+2];
        offset += 3;
    }     

    for (int boneId = 1; boneId < pose.boneCount; boneId++)
    {
        pose.angularVelocities[boneId].x = buffer[offset+0];
        pose.angularVelocities[boneId].y = buffer[offset+1];
        pose.angularVelocities[boneId].z = buffer[offset+2];
        offset += 3;
    }     
    
    Vector3 localRootLinearVelocity = (Vector3){ buffer[offset+0], buffer[offset+1], buffer[offset+2] };
    Vector3 localRootAngularVelocity = (Vector3){ buffer[offset+3], buffer[offset+4], buffer[offset+5] };
    offset += 6;
    
    assert(offset == (pose.boneCount - 1) * (3 + 6 + 3 + 3) + 6);

    Vector3 rootLinearVelocity = Vector3RotateByQuaternion(localRootLinearVelocity, rootRotation);
    Vector3 rootAngularVelocity = Vector3RotateByQuaternion(localRootAngularVelocity, rootRotation);
    
    pose.translations[0] = rootTranslation;
    pose.rotations[0] = rootRotation;
    pose.linearVelocities[0] = rootLinearVelocity;
    pose.angularVelocities[0] = rootAngularVelocity;
}

//----------------------------------------------------------------------------------
// Debug Draw
//----------------------------------------------------------------------------------

static inline void DrawTransform(Transform t, float scale)
{
    Matrix rotMatrix = QuaternionToMatrix(t.rotation);
  
    DrawLine3D(
        t.translation,
        Vector3Add(t.translation, (Vector3){ scale * rotMatrix.m0, scale * rotMatrix.m1, scale * rotMatrix.m2 }),
        RED);
        
    DrawLine3D(
        t.translation,
        Vector3Add(t.translation, (Vector3){ scale * rotMatrix.m4, scale * rotMatrix.m5, scale * rotMatrix.m6 }),
        GREEN);
        
    DrawLine3D(
        t.translation,
        Vector3Add(t.translation, (Vector3){ scale * rotMatrix.m8, scale * rotMatrix.m9, scale * rotMatrix.m10 }),
        BLUE);
}

static inline void DrawModelBindPose(Model model, Color color)
{
    for (int i = 0; i < model.boneCount; i++)
    {
        DrawSphereWires(
            model.bindPose[i].translation,
            0.01f,
            4,
            6,
            color);
            
        DrawTransform(model.bindPose[i], 0.1f);

        if (model.bones[i].parent != -1)
        {
            DrawLine3D(
                model.bindPose[i].translation,
                model.bindPose[model.bones[i].parent].translation,
                color);
        }
    }
}

static inline void DrawModelPoseSkeleton(ModelPose pose, Model model, Color color, float thickness)
{
    for (int i = 0; i < pose.boneCount; i++)
    {
        if (model.bones[i].parent != -1)
        {
            if (thickness > 0.0f)
            {
                DrawCapsule(
                    pose.translations[i],
                    pose.translations[model.bones[i].parent],
                    thickness,
                    5,
                    5,
                    color);      
            }
            else
            {
                DrawLine3D(
                    pose.translations[i],
                    pose.translations[model.bones[i].parent],
                    color);                
            }
        }
    }
}

static inline void DrawModelPoseCylinders(ModelPose pose, Model model, Color color, float* cylinderWidths)
{
    for (int i = 0; i < pose.boneCount; i++)
    {
        if (model.bones[i].parent != -1)
        {
            DrawCylinderWiresEx(
                pose.translations[model.bones[i].parent],
                pose.translations[i],
                cylinderWidths[i],
                cylinderWidths[i],
                15,
                color);   
        }
    }
}

static inline void DrawModelPoseVelocities(ModelPose pose, Color color, float scale, float thickness)
{
    for (int i = 0; i < pose.boneCount; i++)
    {
        if (thickness > 0.0f)
        {
            DrawCapsule(
                pose.translations[i],
                Vector3Add(pose.translations[i], Vector3Scale(pose.linearVelocities[i], scale)),
                thickness,
                5,
                5,
                color);      
        }
        else
        {
            DrawLine3D(
                pose.translations[i],
                Vector3Add(pose.translations[i], Vector3Scale(pose.linearVelocities[i], scale)),
                color);                
        }
    }
}

//----------------------------------------------------------------------------------
// App
//----------------------------------------------------------------------------------

int main(int argc, char **argv)
{
    // Init Window
    
    //const int screenWidth = 1280;
    //const int screenHeight = 720;
    
    const int screenWidth = 640;
    const int screenHeight = 360;
    
    SetConfigFlags(FLAG_VSYNC_HINT);
    InitWindow(screenWidth, screenHeight, "AutoEncoder");
    SetTargetFPS(60);

    // Shaders
    
    Shader shadowShader = LoadShader("./resources/shadow.vs", "./resources/shadow.fs");
    int shadowShaderLightClipNear = GetShaderLocation(shadowShader, "lightClipNear");
    int shadowShaderLightClipFar = GetShaderLocation(shadowShader, "lightClipFar");
    
    Shader skinnedShadowShader = LoadShader("./resources/skinnedShadow.vs", "./resources/shadow.fs");
    int skinnedShadowShaderLightClipNear = GetShaderLocation(skinnedShadowShader, "lightClipNear");
    int skinnedShadowShaderLightClipFar = GetShaderLocation(skinnedShadowShader, "lightClipFar");
    
    Shader skinnedBasicShader = LoadShader("./resources/skinnedBasic.vs", "./resources/basic.fs");
    int skinnedBasicShaderSpecularity = GetShaderLocation(skinnedBasicShader, "specularity");
    int skinnedBasicShaderGlossiness = GetShaderLocation(skinnedBasicShader, "glossiness");
    int skinnedBasicShaderCamClipNear = GetShaderLocation(skinnedBasicShader, "camClipNear");
    int skinnedBasicShaderCamClipFar = GetShaderLocation(skinnedBasicShader, "camClipFar");

    Shader basicShader = LoadShader("./resources/basic.vs", "./resources/basic.fs");
    int basicShaderSpecularity = GetShaderLocation(basicShader, "specularity");
    int basicShaderGlossiness = GetShaderLocation(basicShader, "glossiness");
    int basicShaderCamClipNear = GetShaderLocation(basicShader, "camClipNear");
    int basicShaderCamClipFar = GetShaderLocation(basicShader, "camClipFar");
    
    Shader lightingShader = LoadShader("./resources/post.vs", "./resources/lighting.fs");
    int lightingShaderGBufferColor = GetShaderLocation(lightingShader, "gbufferColor");
    int lightingShaderGBufferNormal = GetShaderLocation(lightingShader, "gbufferNormal");
    int lightingShaderGBufferDepth = GetShaderLocation(lightingShader, "gbufferDepth");
    int lightingShaderSSAO = GetShaderLocation(lightingShader, "ssao");
    int lightingShaderCamPos = GetShaderLocation(lightingShader, "camPos");
    int lightingShaderCamInvViewProj = GetShaderLocation(lightingShader, "camInvViewProj");
    int lightingShaderLightDir = GetShaderLocation(lightingShader, "lightDir");
    int lightingShaderSunColor = GetShaderLocation(lightingShader, "sunColor");
    int lightingShaderSunStrength = GetShaderLocation(lightingShader, "sunStrength");
    int lightingShaderSkyColor = GetShaderLocation(lightingShader, "skyColor");
    int lightingShaderSkyStrength = GetShaderLocation(lightingShader, "skyStrength");
    int lightingShaderGroundStrength = GetShaderLocation(lightingShader, "groundStrength");
    int lightingShaderAmbientStrength = GetShaderLocation(lightingShader, "ambientStrength");
    int lightingShaderExposure = GetShaderLocation(lightingShader, "exposure");
    int lightingShaderCamClipNear = GetShaderLocation(lightingShader, "camClipNear");
    int lightingShaderCamClipFar = GetShaderLocation(lightingShader, "camClipFar");
    
    Shader ssaoShader = LoadShader("./resources/post.vs", "./resources/ssao.fs");
    int ssaoShaderGBufferNormal = GetShaderLocation(ssaoShader, "gbufferNormal");
    int ssaoShaderGBufferDepth = GetShaderLocation(ssaoShader, "gbufferDepth");
    int ssaoShaderCamView = GetShaderLocation(ssaoShader, "camView");
    int ssaoShaderCamProj = GetShaderLocation(ssaoShader, "camProj");
    int ssaoShaderCamInvProj = GetShaderLocation(ssaoShader, "camInvProj");
    int ssaoShaderCamInvViewProj = GetShaderLocation(ssaoShader, "camInvViewProj");
    int ssaoShaderLightViewProj = GetShaderLocation(ssaoShader, "lightViewProj");
    int ssaoShaderShadowMap = GetShaderLocation(ssaoShader, "shadowMap");
    int ssaoShaderShadowInvResolution = GetShaderLocation(ssaoShader, "shadowInvResolution");
    int ssaoShaderCamClipNear = GetShaderLocation(ssaoShader, "camClipNear");
    int ssaoShaderCamClipFar = GetShaderLocation(ssaoShader, "camClipFar");
    int ssaoShaderLightClipNear = GetShaderLocation(ssaoShader, "lightClipNear");
    int ssaoShaderLightClipFar = GetShaderLocation(ssaoShader, "lightClipFar");
    int ssaoShaderLightDir = GetShaderLocation(ssaoShader, "lightDir");
    
    Shader blurShader = LoadShader("./resources/post.vs", "./resources/blur.fs");
    int blurShaderGBufferNormal = GetShaderLocation(blurShader, "gbufferNormal");
    int blurShaderGBufferDepth = GetShaderLocation(blurShader, "gbufferDepth");
    int blurShaderInputTexture = GetShaderLocation(blurShader, "inputTexture");
    int blurShaderCamInvProj = GetShaderLocation(blurShader, "camInvProj");
    int blurShaderCamClipNear = GetShaderLocation(blurShader, "camClipNear");
    int blurShaderCamClipFar = GetShaderLocation(blurShader, "camClipFar");
    int blurShaderInvTextureResolution = GetShaderLocation(blurShader, "invTextureResolution");
    int blurShaderBlurDirection = GetShaderLocation(blurShader, "blurDirection");

    Shader fxaaShader = LoadShader("./resources/post.vs", "./resources/fxaa.fs");
    int fxaaShaderInputTexture = GetShaderLocation(fxaaShader, "inputTexture");
    int fxaaShaderInvTextureResolution = GetShaderLocation(fxaaShader, "invTextureResolution");
    
    // Objects
    
    Mesh groundMesh = GenMeshPlane(20.0f, 20.0f, 10, 10);
    Model groundModel = LoadModelFromMesh(groundMesh);
    Vector3 groundPosition = (Vector3){ 0.0f, -0.01f, 0.0f };
    
    Model genoModel = LoadGenoModel("./resources/Geno.bin");
    Vector3 genoPosition = (Vector3){ 0.0f, 0.0f, 0.0f };
    
    // Animation
    
    ModelTranforms genoAnimation = LoadModelTransforms("./resources/ground1_subject1_xforms.bin");
    ModelPose inputLocalPose = LoadModelPose(genoAnimation.boneCount);
    ModelPose inputGlobalPose = LoadModelPose(genoAnimation.boneCount);
    ModelPose reproLocalPose = LoadModelPose(genoAnimation.boneCount);
    ModelPose reproGlobalPose = LoadModelPose(genoAnimation.boneCount);
    float animationTime = 0.0;
    
    bool draw_cylinders = false;
    // bool draw_cylinders = true;
    
    float cylinderWidths[] = {
0.000, 0.150, 0.140, 0.120, 0.125, 0.100, 0.050, 0.060, 0.080, 0.080, 0.070, 0.060, 0.045, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.000, 0.080, 0.070, 0.060, 0.045, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.010, 0.000, 0.050, 0.065, 0.065, 0.045, 0.055, 0.000, 0.000, 0.050, 0.065, 0.065, 0.045, 0.055, 0.000, 0.000};
    
    // Neural Network
    
    //FeedForwardNetwork encoder = LoadFeedForwardNetwork("./resources/encoder_uniform.bin");
    //FeedForwardNetwork decoder = LoadFeedForwardNetwork("./resources/decoder_uniform.bin");
    FeedForwardNetwork encoder = LoadFeedForwardNetwork("./resources/encoder_fk.bin");
    FeedForwardNetwork decoder = LoadFeedForwardNetwork("./resources/decoder_fk.bin");
    //FeedForwardNetwork encoder = LoadFeedForwardNetwork("./resources/encoder_lengths.bin");
    //FeedForwardNetwork decoder = LoadFeedForwardNetwork("./resources/decoder_lengths.bin");
    //FeedForwardNetwork encoder = LoadFeedForwardNetwork("./resources/encoder_cylinder.bin");
    //FeedForwardNetwork decoder = LoadFeedForwardNetwork("./resources/decoder_cylinder.bin");
    // FeedForwardNetwork encoder = LoadFeedForwardNetwork("./resources/encoder_mesh.bin");
    // FeedForwardNetwork decoder = LoadFeedForwardNetwork("./resources/decoder_mesh.bin");
    FeedForwardInference encoderInference = LoadFeedForwardInference(encoder);
    FeedForwardInference decoderInference = LoadFeedForwardInference(decoder);
    
    assert(FeedForwardNetworkOutputSize(encoder) == FeedForwardNetworkInputSize(decoder));
    
    // Camera
    
    OrbitCamera camera;
    OrbitCameraInit(&camera);
    
    rlSetClipPlanes(0.01f, 50.0f);
    
    // Shadows
    
    Vector3 lightDir = Vector3Normalize((Vector3){ 0.35f, -1.0f, -0.35f });
    
    ShadowLight shadowLight = (ShadowLight){ 0 };
    shadowLight.target = Vector3Zero();
    shadowLight.position = Vector3Scale(lightDir, -5.0f);
    shadowLight.up = (Vector3){ 0.0f, 1.0f, 0.0f };
    shadowLight.width = 5.0f;
    shadowLight.height = 5.0f;
    shadowLight.near = 0.01f;
    shadowLight.far = 10.0f;
    
    int shadowWidth = 1024;
    int shadowHeight = 1024;
    Vector2 shadowInvResolution = (Vector2){ 1.0f / shadowWidth, 1.0f / shadowHeight };
    RenderTexture2D shadowMap = LoadShadowMap(shadowWidth, shadowHeight);    
    
    // GBuffer and Render Textures
    
    GBuffer gbuffer = LoadGBuffer(screenWidth, screenHeight);
    RenderTexture2D lighted = LoadRenderTexture(screenWidth, screenHeight);
    RenderTexture2D ssaoFront = LoadRenderTexture(screenWidth, screenHeight);
    RenderTexture2D ssaoBack = LoadRenderTexture(screenWidth, screenHeight);
    
    // UI
    
    bool use_autoencoder = true;
    //bool use_autoencoder = false;
    bool root_error = false;
    bool wrist_error = false;
    
    bool modelOnReproduction = true;
    // bool modelOnReproduction = false;
    
    int activeCylinder = 0;
    
    // Go
    
    while (!WindowShouldClose())
    {
        // Animation
        
        ModelTransformsSampleLinear(inputLocalPose, genoAnimation, animationTime, 1.0f / 60.0f);        

        // Auto-Encode

        if (use_autoencoder)
        {
            assert(FeedForwardNetworkInputSize(encoder) == (inputLocalPose.boneCount - 1) * (3 + 6 + 3 + 3) + 6);
            assert(FeedForwardNetworkOutputSize(decoder) == (inputLocalPose.boneCount - 1) * (3 + 6 + 3 + 3) + 6);
            assert(FeedForwardNetworkOutputSize(decoder) == FeedForwardNetworkInputSize(encoder));
            
            ModelPoseWriteNetworkInput(
                FeedForwardInferenceInputBuffer(encoderInference, encoder), 
                inputLocalPose);
            
            FeedForwardInferenceEvaluate(encoderInference, encoder);
            
            memcpy(
                FeedForwardInferenceInputBuffer(decoderInference, decoder), 
                FeedForwardInferenceOutputBuffer(encoderInference, encoder), 
                sizeof(float) * FeedForwardNetworkOutputSize(encoder));
            
            FeedForwardInferenceEvaluate(decoderInference, decoder);
            
            ModelPoseReadNetworkOutput( 
                FeedForwardInferenceOutputBuffer(decoderInference, decoder),   
                reproLocalPose,            
                inputLocalPose.translations[0], 
                inputLocalPose.rotations[0]);
        }
        else
        {
            ModelPoseCopy(reproLocalPose, inputLocalPose);
        }
        
        ////////////

        if (root_error)
        {
            float error_degrees = 5.0f;
            reproLocalPose.rotations[0] = QuaternionMultiply(
                QuaternionFromAxisAngle((Vector3){0.0f, 0.0f, 1.0f}, M_PI * (error_degrees / 180.0f)),
                reproLocalPose.rotations[0]);
        }

        if (wrist_error)
        {
            float error_degrees = 5.0f;
            reproLocalPose.rotations[38] = QuaternionMultiply(
                QuaternionFromAxisAngle((Vector3){0.0f, 0.0f, 1.0f}, M_PI * (error_degrees / 180.0f)),
                reproLocalPose.rotations[38]); 
        }
        
        ////////////

        ModelPoseForwardKinematics(inputGlobalPose, inputLocalPose, genoModel);
        ModelPoseForwardKinematics(reproGlobalPose, reproLocalPose, genoModel);
        
        UpdateModelPose(genoModel, modelOnReproduction ? reproGlobalPose : inputGlobalPose);
        
        //ModelTransformsSampleLinear(inputLocalPose, genoAnimation, animationTime, 1.0f / 60.0f);        
        //ModelPoseForwardKinematics(inputGlobalPose, inputLocalPose, genoModel);
        //UpdateModelPose(genoModel, inputGlobalPose);
        
        // Shadow Light Tracks Character
        
        Vector3 hipPosition = reproGlobalPose.translations[0];
        
        shadowLight.target = (Vector3){ hipPosition.x, 0.0f, hipPosition.z };
        shadowLight.position = Vector3Add(shadowLight.target, Vector3Scale(lightDir, -5.0f));

        // Update Camera
        
        OrbitCameraUpdate(
            &camera,
            // (Vector3){ hipPosition.x, 0.75f, hipPosition.z },
            (Vector3){ hipPosition.x, 0.5f, hipPosition.z },
            (IsKeyDown(KEY_LEFT_CONTROL) && IsMouseButtonDown(0)) ? GetMouseDelta().x : 0.0f,
            (IsKeyDown(KEY_LEFT_CONTROL) && IsMouseButtonDown(0)) ? GetMouseDelta().y : 0.0f,
            (IsKeyDown(KEY_LEFT_CONTROL) && IsMouseButtonDown(1)) ? GetMouseDelta().x : 0.0f,
            (IsKeyDown(KEY_LEFT_CONTROL) && IsMouseButtonDown(1)) ? GetMouseDelta().y : 0.0f,
            GetMouseWheelMove(),
            GetFrameTime());
        
        // Render
        
        rlDisableColorBlend();
        
        BeginDrawing();
        
        // Render Shadow Maps
        
        BeginShadowMap(shadowMap, shadowLight);  
        
        Matrix lightViewProj = MatrixMultiply(rlGetMatrixModelview(), rlGetMatrixProjection());
        float lightClipNear = rlGetCullDistanceNear();
        float lightClipFar = rlGetCullDistanceFar();
        
        SetShaderValue(shadowShader, shadowShaderLightClipNear, &lightClipNear, SHADER_UNIFORM_FLOAT);
        SetShaderValue(shadowShader, shadowShaderLightClipFar, &lightClipFar, SHADER_UNIFORM_FLOAT);
        SetShaderValue(skinnedShadowShader, skinnedShadowShaderLightClipNear, &lightClipNear, SHADER_UNIFORM_FLOAT);
        SetShaderValue(skinnedShadowShader, skinnedShadowShaderLightClipFar, &lightClipFar, SHADER_UNIFORM_FLOAT);
        
        groundModel.materials[0].shader = shadowShader;
        DrawModel(groundModel, groundPosition, 1.0f, WHITE);
        
        genoModel.materials[0].shader = skinnedShadowShader;
        DrawModel(genoModel, genoPosition, 1.0f, WHITE);
        
        EndShadowMap();
        
        // Render GBuffer
        
        BeginGBuffer(gbuffer, camera.cam3d);
        
        Matrix camView = rlGetMatrixModelview();
        Matrix camProj = rlGetMatrixProjection();
        Matrix camInvProj = MatrixInvert(camProj);
        Matrix camInvViewProj = MatrixInvert(MatrixMultiply(camView, camProj));
        float camClipNear = rlGetCullDistanceNear();
        float camClipFar = rlGetCullDistanceFar();

        float specularity = 0.5f;
        float glossiness = 10.0f;        
        
        SetShaderValue(basicShader, basicShaderSpecularity, &specularity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(basicShader, basicShaderGlossiness, &glossiness, SHADER_UNIFORM_FLOAT);
        SetShaderValue(basicShader, basicShaderCamClipNear, &camClipNear, SHADER_UNIFORM_FLOAT);
        SetShaderValue(basicShader, basicShaderCamClipFar, &camClipFar, SHADER_UNIFORM_FLOAT);
        
        SetShaderValue(skinnedBasicShader, skinnedBasicShaderSpecularity, &specularity, SHADER_UNIFORM_FLOAT);
        SetShaderValue(skinnedBasicShader, skinnedBasicShaderGlossiness, &glossiness, SHADER_UNIFORM_FLOAT);
        SetShaderValue(skinnedBasicShader, skinnedBasicShaderCamClipNear, &camClipNear, SHADER_UNIFORM_FLOAT);
        SetShaderValue(skinnedBasicShader, skinnedBasicShaderCamClipFar, &camClipFar, SHADER_UNIFORM_FLOAT);        
        
        groundModel.materials[0].shader = basicShader;
        DrawModel(groundModel, groundPosition, 1.0f, (Color){ 190, 190, 190, 255 });
        
        genoModel.materials[0].shader = skinnedBasicShader;
        DrawModel(genoModel, genoPosition, 1.0f, ORANGE);       
        
        EndGBuffer(screenWidth, screenHeight);
        
        // Render SSAO and Shadows
        
        BeginTextureMode(ssaoFront);
        
        BeginShaderMode(ssaoShader);
        
        SetShaderValueTexture(ssaoShader, ssaoShaderGBufferNormal, gbuffer.normal);
        SetShaderValueTexture(ssaoShader, ssaoShaderGBufferDepth, gbuffer.depth);
        SetShaderValueMatrix(ssaoShader, ssaoShaderCamView, camView);
        SetShaderValueMatrix(ssaoShader, ssaoShaderCamProj, camProj);
        SetShaderValueMatrix(ssaoShader, ssaoShaderCamInvProj, camInvProj);
        SetShaderValueMatrix(ssaoShader, ssaoShaderCamInvViewProj, camInvViewProj);
        SetShaderValueMatrix(ssaoShader, ssaoShaderLightViewProj, lightViewProj);
        SetShaderValueShadowMap(ssaoShader, ssaoShaderShadowMap, shadowMap);
        SetShaderValue(ssaoShader, ssaoShaderShadowInvResolution, &shadowInvResolution, SHADER_UNIFORM_VEC2);
        SetShaderValue(ssaoShader, ssaoShaderCamClipNear, &camClipNear, SHADER_UNIFORM_FLOAT);
        SetShaderValue(ssaoShader, ssaoShaderCamClipFar, &camClipFar, SHADER_UNIFORM_FLOAT);
        SetShaderValue(ssaoShader, ssaoShaderLightClipNear, &lightClipNear, SHADER_UNIFORM_FLOAT);
        SetShaderValue(ssaoShader, ssaoShaderLightClipFar, &lightClipFar, SHADER_UNIFORM_FLOAT);
        SetShaderValue(ssaoShader, ssaoShaderLightDir, &lightDir, SHADER_UNIFORM_VEC3);
        
        ClearBackground(WHITE);
        
        DrawTextureRec(
            ssaoFront.texture,
            (Rectangle){ 0, 0, ssaoFront.texture.width, -ssaoFront.texture.height },
            (Vector2){ 0, 0 },
            WHITE);

        EndShaderMode();

        EndTextureMode();
        
        // Blur Horizontal
        
        BeginTextureMode(ssaoBack);
        
        BeginShaderMode(blurShader);
        
        Vector2 blurDirection = (Vector2){ 1.0f, 0.0f };
        Vector2 blurInvTextureResolution = (Vector2){ 1.0f / ssaoFront.texture.width, 1.0f / ssaoFront.texture.height };
        
        SetShaderValueTexture(blurShader, blurShaderGBufferNormal, gbuffer.normal);
        SetShaderValueTexture(blurShader, blurShaderGBufferDepth, gbuffer.depth);
        SetShaderValueTexture(blurShader, blurShaderInputTexture, ssaoFront.texture);
        SetShaderValueMatrix(blurShader, blurShaderCamInvProj, camInvProj);
        SetShaderValue(blurShader, blurShaderCamClipNear, &camClipNear, SHADER_UNIFORM_FLOAT);
        SetShaderValue(blurShader, blurShaderCamClipFar, &camClipFar, SHADER_UNIFORM_FLOAT);
        SetShaderValue(blurShader, blurShaderInvTextureResolution, &blurInvTextureResolution, SHADER_UNIFORM_VEC2);
        SetShaderValue(blurShader, blurShaderBlurDirection, &blurDirection, SHADER_UNIFORM_VEC2);

        DrawTextureRec(
            ssaoBack.texture,
            (Rectangle){ 0, 0, ssaoBack.texture.width, -ssaoBack.texture.height },
            (Vector2){ 0, 0 },
            WHITE);

        EndShaderMode();

        EndTextureMode();
      
        // Blur Vertical
        
        BeginTextureMode(ssaoFront);
        
        BeginShaderMode(blurShader);
        
        blurDirection = (Vector2){ 0.0f, 1.0f };
        
        SetShaderValueTexture(blurShader, blurShaderInputTexture, ssaoBack.texture);
        SetShaderValue(blurShader, blurShaderBlurDirection, &blurDirection, SHADER_UNIFORM_VEC2);

        DrawTextureRec(
            ssaoFront.texture,
            (Rectangle){ 0, 0, ssaoFront.texture.width, -ssaoFront.texture.height },
            (Vector2){ 0, 0 },
            WHITE);

        EndShaderMode();

        EndTextureMode();
      
        // Light GBuffer
        
        BeginTextureMode(lighted);
        
        BeginShaderMode(lightingShader);
        
        Vector3 sunColor = (Vector3){ 253.0f / 255.0f, 255.0f / 255.0f, 232.0f / 255.0f };
        float sunStrength = 0.25f;
        Vector3 skyColor = (Vector3){ 174.0f / 255.0f, 183.0f / 255.0f, 190.0f / 255.0f };
        float skyStrength = 0.15f;
        float groundStrength = 0.1f;
        float ambientStrength = 1.0f;
        float exposure = 0.9f;
        
        SetShaderValueTexture(lightingShader, lightingShaderGBufferColor, gbuffer.color);
        SetShaderValueTexture(lightingShader, lightingShaderGBufferNormal, gbuffer.normal);
        SetShaderValueTexture(lightingShader, lightingShaderGBufferDepth, gbuffer.depth);
        SetShaderValueTexture(lightingShader, lightingShaderSSAO, ssaoFront.texture);
        SetShaderValue(lightingShader, lightingShaderCamPos, &camera.cam3d.position, SHADER_UNIFORM_VEC3);
        SetShaderValueMatrix(lightingShader, lightingShaderCamInvViewProj, camInvViewProj);
        SetShaderValue(lightingShader, lightingShaderLightDir, &lightDir, SHADER_UNIFORM_VEC3);
        SetShaderValue(lightingShader, lightingShaderSunColor, &sunColor, SHADER_UNIFORM_VEC3);
        SetShaderValue(lightingShader, lightingShaderSunStrength, &sunStrength, SHADER_UNIFORM_FLOAT);
        SetShaderValue(lightingShader, lightingShaderSkyColor, &skyColor, SHADER_UNIFORM_VEC3);
        SetShaderValue(lightingShader, lightingShaderSkyStrength, &skyStrength, SHADER_UNIFORM_FLOAT);
        SetShaderValue(lightingShader, lightingShaderGroundStrength, &groundStrength, SHADER_UNIFORM_FLOAT);
        SetShaderValue(lightingShader, lightingShaderAmbientStrength, &ambientStrength, SHADER_UNIFORM_FLOAT);
        SetShaderValue(lightingShader, lightingShaderExposure, &exposure, SHADER_UNIFORM_FLOAT);
        SetShaderValue(lightingShader, lightingShaderCamClipNear, &camClipNear, SHADER_UNIFORM_FLOAT);
        SetShaderValue(lightingShader, lightingShaderCamClipFar, &camClipFar, SHADER_UNIFORM_FLOAT);
        
        ClearBackground(RAYWHITE);
        
        DrawTextureRec(
            gbuffer.color,
            (Rectangle){ 0, 0, gbuffer.color.width, -gbuffer.color.height },
            (Vector2){ 0, 0 },
            WHITE);
        
        EndShaderMode();        
        
        // Debug Draw
        
        BeginMode3D(camera.cam3d);
        
        DrawModelPoseSkeleton(inputGlobalPose, genoModel, GREEN, 0.005f);
        //DrawModelPoseVelocities(inputGlobalPose, GREEN, 0.1f, 0.0f);
        
        DrawModelPoseSkeleton(reproGlobalPose, genoModel, RED, 0.005f);
        //DrawModelPoseVelocities(reproGlobalPose, RED, 0.1f, 0.0f);
        
        if (draw_cylinders)
        {
            DrawModelPoseCylinders(inputGlobalPose, genoModel, GREEN, cylinderWidths);            
        }
  
        EndMode3D();

        EndTextureMode();
        
        // Render Final with FXAA
        
        BeginShaderMode(fxaaShader);

        Vector2 fxaaInvTextureResolution = (Vector2){ 1.0f / lighted.texture.width, 1.0f / lighted.texture.height };
        
        SetShaderValueTexture(fxaaShader, fxaaShaderInputTexture, lighted.texture);
        SetShaderValue(fxaaShader, fxaaShaderInvTextureResolution, &fxaaInvTextureResolution, SHADER_UNIFORM_VEC2);
        
        DrawTextureRec(
            lighted.texture,
            (Rectangle){ 0, 0, lighted.texture.width, -lighted.texture.height },
            (Vector2){ 0, 0 },
            WHITE);
        
        EndShaderMode();
  
        // UI
  
        rlEnableColorBlend();
        
        /*
        GuiGroupBox((Rectangle){ 20, 10, 190, 180 }, "Camera");

        GuiLabel((Rectangle){ 30, 20, 150, 20 }, "Ctrl + Left Click - Rotate");
        GuiLabel((Rectangle){ 30, 40, 150, 20 }, "Ctrl + Right Click - Pan");
        GuiLabel((Rectangle){ 30, 60, 150, 20 }, "Mouse Scroll - Zoom");
        GuiLabel((Rectangle){ 30, 80, 150, 20 }, TextFormat("Target: [% 5.3f % 5.3f % 5.3f]", camera.cam3d.target.x, camera.cam3d.target.y, camera.cam3d.target.z));
        GuiLabel((Rectangle){ 30, 100, 150, 20 }, TextFormat("Offset: [% 5.3f % 5.3f % 5.3f]", camera.offset.x, camera.offset.y, camera.offset.z));
        GuiLabel((Rectangle){ 30, 120, 150, 20 }, TextFormat("Azimuth: %5.3f", camera.azimuth));
        GuiLabel((Rectangle){ 30, 140, 150, 20 }, TextFormat("Altitude: %5.3f", camera.altitude));
        GuiLabel((Rectangle){ 30, 160, 150, 20 }, TextFormat("Distance: %5.3f", camera.distance));
        */
        
        // Options
        
        // float options_offset = 200;
        float options_offset = 10;
        
        /*
        GuiGroupBox((Rectangle){ 20, options_offset, 160, 170 }, "Options");
        GuiCheckBox((Rectangle){ 30, options_offset + 20, 20, 20 }, "Draw Cylinders", &draw_cylinders);
        GuiCheckBox((Rectangle){ 30, options_offset + 50, 20, 20 }, "Toggle Root Error", &root_error);
        GuiCheckBox((Rectangle){ 30, options_offset + 80, 20, 20 }, "Toggle Wrist Error", &wrist_error);
        GuiCheckBox((Rectangle){ 30, options_offset + 110, 20, 20 }, "Use AutoEncoder", &use_autoencoder);
        GuiCheckBox((Rectangle){ 30, options_offset + 140, 20, 20 }, "Mesh on Reproduction", &modelOnReproduction);
        */
        
        /*
        GuiGroupBox((Rectangle){ 20, options_offset, 160, 80 }, "Options");
        GuiCheckBox((Rectangle){ 30, options_offset + 20, 20, 20 }, "Toggle Root Error", &root_error);
        GuiCheckBox((Rectangle){ 30, options_offset + 50, 20, 20 }, "Toggle Wrist Error", &wrist_error);
        */
        
        GuiGroupBox((Rectangle){ 20, options_offset, 160, 50 }, "Options");
        GuiCheckBox((Rectangle){ 30, options_offset + 20, 20, 20 }, "Mesh on Reproduction", &modelOnReproduction);
        
        // Time Slider
        
        GuiSlider((Rectangle){ 50, screenHeight - 50, screenWidth - 100, 20 }, 
            "Time", TextFormat("%6.2f", animationTime), &animationTime, 
            0.0f, genoAnimation.frameCount / 60);
  
        // Cylinder Fitter
  
        /*
        if (draw_cylinders)
        {
            float activeCylinderFloat = activeCylinder;
      
            GuiSlider((Rectangle){ 50, screenHeight - 100, screenWidth - 300, 20 }, 
                "Cylinder", genoModel.bones[activeCylinder].name, &activeCylinderFloat, 
                0.0f, genoAnimation.boneCount - 1);
      
            activeCylinder = Clamp((int)activeCylinderFloat, 0, genoAnimation.boneCount - 1);
            
            GuiSlider((Rectangle){ 50, screenHeight - 150, 300, 20 }, 
                "Width", TextFormat("%4.2f", cylinderWidths[activeCylinder]), &cylinderWidths[activeCylinder], 
                0.0f, 1.0f);
        }
        */
  
        EndDrawing();
    }

    UnloadRenderTexture(lighted);
    UnloadRenderTexture(ssaoBack);
    UnloadRenderTexture(ssaoFront);
    UnloadRenderTexture(lighted);
    UnloadGBuffer(gbuffer);

    UnloadShadowMap(shadowMap);
    
    UnloadFeedForwardNetwork(encoder);
    UnloadFeedForwardNetwork(decoder);
    UnloadFeedForwardInference(encoderInference);
    UnloadFeedForwardInference(decoderInference);
    
    UnloadModelTransforms(genoAnimation);
    UnloadModelPose(inputLocalPose);
    UnloadModelPose(inputGlobalPose);
    UnloadModelPose(reproLocalPose);
    UnloadModelPose(reproGlobalPose);
    
    UnloadModel(genoModel);
    UnloadModel(groundModel);
    
    UnloadShader(fxaaShader);    
    UnloadShader(blurShader);    
    UnloadShader(ssaoShader);    
    UnloadShader(lightingShader);    
    UnloadShader(basicShader);    
    UnloadShader(skinnedBasicShader);
    UnloadShader(skinnedShadowShader);
    UnloadShader(shadowShader);
        
    CloseWindow();

    return 0;
}

