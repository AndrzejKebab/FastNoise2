#pragma once
#include "BasicGenerators.h"

namespace FastNoise
{
    class ErosionFilter : public virtual Seeded<ScalableGenerator>
    {
    public:
        const Metadata& GetMetadata() const override;

        void SetSource( SmartNodeArg<> gen ) { this->SetSourceMemberVariable( mSource, gen ); }
        void SetFadeTarget( SmartNodeArg<> gen ) { this->SetSourceMemberVariable( mFadeTarget, gen ); }
        void SetFadeTarget( float value ) { mFadeTarget = value; }

        void SetValleyHeight( float value ) { mValleyHeight = value; }
        void SetPeakHeight( float value ) { mPeakHeight = value; }
        void SetOctaveCount( int value ) { mOctaves = value; }
        void SetLacunarity( float value ) { mLacunarity = value; }
        void SetGain( float value ) { mGain = value; }
        void SetStrength( float value ) { mStrength = value; }
        void SetGullyWeight( float value ) { mGullyWeight = value; }
        void SetDetail( float value ) { mDetail = value; }
        void SetRidgeRounding( float value ) { mRidgeRounding = value; }
        void SetCreaseRounding( float value ) { mCreaseRounding = value; }
        void SetAssumedSlope( float value ) { mAssumedSlope = value; }
        void SetCellScale( float value ) { mCellScale = value; }
        void SetNormalization( float value ) { mNormalization = value; }

    protected:
        GeneratorSource mSource;
        HybridSource mFadeTarget = 0.0f;
        float mValleyHeight = 0.0f;
        float mPeakHeight = 500.0f;
        int   mOctaves = 5;
        float mLacunarity = 2.0f;
        float mGain = 0.5f;
        float mStrength = 0.22f;
        float mGullyWeight = 0.5f;
        float mDetail = 1.5f;
        float mRidgeRounding = 0.1f;
        float mCreaseRounding = 0.0f;
        float mAssumedSlope = 0.7f;
        float mCellScale = 0.7f;
        float mNormalization = 0.5f;
    };

#ifdef FASTNOISE_METADATA
    template<>
    struct MetadataT<ErosionFilter> : MetadataT<Seeded<ScalableGenerator>>
    {
        SmartNode<> CreateNode( FastSIMD::FeatureSet ) const override;

        MetadataT()
        {
            groups.push_back( "Modifiers" );

            this->AddGeneratorSource( { "Source",
                "The height to erode, in the same unit as the positions\n"
                "Its slope is exact for Simplex, SuperSimplex, Perlin and Value\n"
                "Any other source is sampled 4 more times to find its slope" },
                &ErosionFilter::SetSource );

            this->AddHybridSource( { "Fade Target",
                "-1 on a valley floor, 1 on a peak: what the gullies fade to where the ground is level\n"
                "With no node connected it is the source's height between Valley Height and Peak Height,\n"
                "and this number is added to it" },
                0.0f, &ErosionFilter::SetFadeTarget, &ErosionFilter::SetFadeTarget );

            this->AddVariable( { "Valley Height", "Source height where the Fade Target is -1, used when no node is connected to it" },
                0.0f, &ErosionFilter::SetValleyHeight );
            this->AddVariable( { "Peak Height", "Source height where the Fade Target is 1, used when no node is connected to it" },
                500.0f, &ErosionFilter::SetPeakHeight );

            this->AddVariable( { "Octaves",
                "Number of gully sizes, the first as wide as the Feature Scale\n"
                "Each octave costs 16 cells" },
                5, &ErosionFilter::SetOctaveCount, 1, 16 );
            this->AddVariable( { "Lacunarity", "How much narrower each next gully size is" },
                2.0f, &ErosionFilter::SetLacunarity );
            this->AddVariable( { "Gain", "How much lower each next gully size is" },
                0.5f, &ErosionFilter::SetGain );
            this->AddVariable( { "Strength", "Height of the widest gullies, as a share of the Feature Scale" },
                0.22f, &ErosionFilter::SetStrength );
            this->AddVariable( { "Gully Weight",
                "Height of the gullies against the height of the peaks and valley floors\n"
                "Lower values give pointed peaks" },
                0.5f, &ErosionFilter::SetGullyWeight, 0.0f, 1.0f );
            this->AddVariable( { "Detail", "Higher values let the narrow gullies show on gentler slopes" },
                1.5f, &ErosionFilter::SetDetail, 0.0f );
            this->AddVariable( { "Ridge Rounding", "Keeps the narrow gullies off the top of a wider ridge" },
                0.1f, &ErosionFilter::SetRidgeRounding, 0.0f, 1.0f );
            this->AddVariable( { "Crease Rounding", "Keeps the narrow gullies off the floor of a wider gully" },
                0.0f, &ErosionFilter::SetCreaseRounding, 0.0f, 1.0f );
            this->AddVariable( { "Assumed Slope",
                "The slope the first octave takes the ground to have, whatever its real slope\n"
                "Lower values let each octave turn the next one more\n"
                "It is also the slope from which the first octave has its whole height" },
                0.7f, &ErosionFilter::SetAssumedSlope, 0.01f );
            this->AddVariable( { "Cell Scale",
                "Size of the cells the gullies are laid in, as a share of the gully width\n"
                "Lower values break a gully up sooner, higher values make it long and straight" },
                0.7f, &ErosionFilter::SetCellScale, 0.1f );
            this->AddVariable( { "Normalization",
                "How far the gullies keep their whole height where two cells disagree\n"
                "0 lets them flatten out, 1 joins them with sharp ends" },
                0.5f, &ErosionFilter::SetNormalization, 0.0f, 1.0f );

            description =
                "Cuts branching gullies and ridges into a height, running down its slope\n"
                "Every octave turns the next one by its own slope, so narrow gullies run into wide ones\n"
                "Each point is computed alone: no simulation, and no neighbours are read\n"
                "In 3D and 4D the gullies run along the first two axes, and the source and the Fade Target use every axis\n"
                "After Rune Skovbo Johansen's erosion filter";
        }
    };
#endif
} // namespace FastNoise
